import argparse
import os
from pathlib import Path

import h5py
import numpy as np

from envs.wrapper.robosuite import RobosuiteVLAEnv

LIBERO_TASKS = ("libero_spatial", "libero_object", "libero_goal", "libero_100")


class LiftScriptedPolicy:
    PHASE_ALIGN = 0
    PHASE_DESCEND = 1
    PHASE_GRASP = 2
    PHASE_LIFT = 3

    GRIPPER_OPEN = -1.0
    GRIPPER_CLOSE = 1.0

    def __init__(self, align_steps=25, descend_steps=35, grasp_steps=20, gain=10.0):
        self.align_steps = align_steps
        self.descend_steps = descend_steps
        self.grasp_steps = grasp_steps
        self.gain = gain
        self.reset()

    def reset(self):
        self.phase = self.PHASE_ALIGN
        self._step_in_phase = 0

    def get_action(self, obs, cube_pos):
        eef_pos = obs["proprio"][:3]
        action = np.zeros(7, dtype=np.float32)

        if self.phase == self.PHASE_ALIGN:
            delta_xy = cube_pos[:2] - eef_pos[:2]
            action[:2] = np.clip(delta_xy * self.gain, -1.0, 1.0)
            action[6] = self.GRIPPER_OPEN
            self._step_in_phase += 1
            if np.linalg.norm(delta_xy) < 0.005 or self._step_in_phase > self.align_steps:
                self.phase = self.PHASE_DESCEND
                self._step_in_phase = 0
        elif self.phase == self.PHASE_DESCEND:
            action[2] = -1.0
            action[6] = self.GRIPPER_OPEN
            self._step_in_phase += 1
            if self._step_in_phase >= self.descend_steps:
                self.phase = self.PHASE_GRASP
                self._step_in_phase = 0
        elif self.phase == self.PHASE_GRASP:
            action[2] = -0.2
            action[6] = self.GRIPPER_CLOSE
            self._step_in_phase += 1
            if self._step_in_phase >= self.grasp_steps:
                self.phase = self.PHASE_LIFT
                self._step_in_phase = 0
        elif self.phase == self.PHASE_LIFT:
            action[2] = 1.0
            action[6] = self.GRIPPER_CLOSE

        return action


def collect_lift(num_episodes, output_path, image_size=224, horizon=200, action_noise=0.05):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    env = RobosuiteVLAEnv(task="Lift", image_size=image_size, horizon=horizon)
    policy = LiftScriptedPolicy()
    success_count = 0

    with h5py.File(output_path, 'w') as f:
        episodes_grp = f.create_group('episodes')

        for ep in range(num_episodes):
            obs = env.reset()
            policy.reset()
            images, actions, proprios, phases = [], [], [], []

            for step in range(horizon):
                cube_pos = env.get_cube_pos()
                phases.append(policy.phase)
                action = policy.get_action(obs, cube_pos)

                if action_noise > 0:
                    noise = np.random.normal(0, action_noise, size=action[:6].shape).astype(np.float32)
                    action[:6] = np.clip(action[:6] + noise, -1.0, 1.0)

                images.append(obs["image"].copy())
                proprios.append(obs["proprio"].copy())
                actions.append(action.copy())

                obs, reward, done, info = env.step(action)
                if done:
                    break

            ep_grp = episodes_grp.create_group(f"episode_{ep:04d}")
            ep_grp.create_dataset('images', data=np.stack(images), dtype='uint8', compression='gzip', compression_opts=4)
            ep_grp.create_dataset('actions', data=np.stack(actions), dtype='float32')
            ep_grp.create_dataset('proprio', data=np.stack(proprios), dtype='float32')
            ep_grp.create_dataset('phases', data=np.array(phases, dtype=np.int8))
            ep_grp.create_dataset('instruction', data=env.instruction)

            is_success = info.get("success", False)
            success_count += int(is_success)
            print(f"Episode {ep + 1}/{num_episodes}  steps={len(images)}  success={is_success}  rate={success_count / (ep + 1):.1%}")

    env.close()
    success_rate = (success_count / num_episodes) if num_episodes > 0 else 0.0
    print(f"\nSaved {num_episodes} episodes to {output_path}  success_rate={success_rate:.1%}")


def _find_libero_hdf5(suite_name):
    from libero.libero import get_libero_path
    dataset_dir = os.path.join(get_libero_path("datasets"), suite_name)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"{dataset_dir} not found, run with --download first")
    files = sorted(Path(dataset_dir).glob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No HDF5 files in {dataset_dir}")
    return files


def collect_libero(suite_name, output_path, image_size=224, max_demos_per_task=50, download=False):
    from libero.libero import benchmark
    from envs.wrapper.libero import translate_instruction
    import cv2

    if download:
        from libero.libero.utils.download_utils import libero_dataset_download
        print(f"Downloading {suite_name} from HuggingFace...")
        libero_dataset_download(datasets=suite_name, use_huggingface=True, check_overwrite=False)

    hdf5_files = _find_libero_hdf5(suite_name)
    suite = benchmark.get_benchmark_dict()[suite_name]()

    task_langs = {}
    for i in range(suite.n_tasks):
        t = suite.get_task(i)
        task_langs[t.name] = t.language

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    global_idx = 0
    total_steps = 0

    with h5py.File(output_path, "w") as out_f:
        episodes_grp = out_f.create_group("episodes")

        for hdf5_path in hdf5_files:
            task_name = hdf5_path.stem.removesuffix("_demo")
            instruction = translate_instruction(
                task_langs.get(task_name, task_name.replace("_", " ")))
            print(f"\n[{task_name}] instruction: {instruction}")

            with h5py.File(hdf5_path, "r") as in_f:
                data = in_f["data"]
                demo_keys = sorted(data.keys())[:max_demos_per_task]

                for dk in demo_keys:
                    demo = data[dk]
                    actions = demo["actions"][:].astype(np.float32)
                    T = actions.shape[0]

                    raw_images = demo["obs"]["agentview_rgb"][:][:, ::-1]
                    if raw_images.shape[1] != image_size or raw_images.shape[2] != image_size:
                        resized = np.stack([
                            cv2.resize(raw_images[i], (image_size, image_size),
                                       interpolation=cv2.INTER_AREA)
                            for i in range(T)
                        ])
                    else:
                        resized = np.ascontiguousarray(raw_images)

                    ee_pos = demo["obs"]["ee_pos"][:].astype(np.float32)
                    ee_ori = demo["obs"]["ee_ori"][:].astype(np.float32)
                    gripper = demo["obs"]["gripper_states"][:, :1].astype(np.float32)
                    proprio = np.concatenate([ee_pos, ee_ori, gripper], axis=1)

                    ep_key = f"episode_{global_idx:04d}"
                    ep_grp = episodes_grp.create_group(ep_key)
                    ep_grp.create_dataset("images", data=resized, dtype="uint8",
                                          compression="gzip", compression_opts=4)
                    ep_grp.create_dataset("actions", data=actions, dtype="float32")
                    ep_grp.create_dataset("proprio", data=proprio, dtype="float32")
                    ep_grp.create_dataset("instruction", data=instruction)
                    ep_grp.attrs["task_name"] = task_name
                    ep_grp.attrs["source_demo"] = dk

                    global_idx += 1
                    total_steps += T

                print(f"  converted {len(demo_keys)} demos")

    print(f"\nDone: {global_idx} episodes, {total_steps} total steps -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="libero_spatial",
                        choices=["lift"] + list(LIBERO_TASKS))
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--action_noise", type=float, default=0.05)
    parser.add_argument("--max_demos_per_task", type=int, default=50)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    output = args.output or f"dataset/data/{args.task}.hdf5"

    if args.task == "lift":
        collect_lift(args.num_episodes, output, args.image_size, args.horizon, args.action_noise)
    else:
        collect_libero(args.task, output, args.image_size, args.max_demos_per_task, args.download)
