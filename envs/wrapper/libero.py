import os
import numpy as np

try:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    HAS_LIBERO = True
except ImportError:
    HAS_LIBERO = False

from robosuite.utils.transform_utils import quat2axisangle

DUMMY_ACTION = [0.0] * 7
SETTLE_STEPS = 5

LIBERO_ZH = {
    "pick up the black bowl between the plate and the ramekin and place it on the plate": "拿起盘子和小碗之间的黑碗，放到盘子上",
    "pick up the black bowl next to the ramekin and place it on the plate": "拿起小碗旁边的黑碗，放到盘子上",
    "pick up the black bowl from table center and place it on the plate": "拿起桌子中央的黑碗，放到盘子上",
    "pick up the black bowl on the cookie box and place it on the plate": "拿起饼干盒上的黑碗，放到盘子上",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": "拿起木柜顶层抽屉里的黑碗，放到盘子上",
    "pick up the black bowl on the ramekin and place it on the plate": "拿起小碗上面的黑碗，放到盘子上",
    "pick up the black bowl next to the cookie box and place it on the plate": "拿起饼干盒旁边的黑碗，放到盘子上",
    "pick up the black bowl on the stove and place it on the plate": "拿起炉灶上的黑碗，放到盘子上",
    "pick up the black bowl next to the plate and place it on the plate": "拿起盘子旁边的黑碗，放到盘子上",
    "pick up the black bowl on the wooden cabinet and place it on the plate": "拿起木柜上的黑碗，放到盘子上",
}


def translate_instruction(text):
    return LIBERO_ZH.get(text, text)


class LiberoVLAEnv:
    def __init__(self, task_suite_name="libero_spatial", task_id=0,
                 image_size=224, seed=0, has_renderer=False):
        if not HAS_LIBERO:
            raise ImportError("libero is required: pip install hf-libero")

        benchmark_dict = benchmark.get_benchmark_dict()
        self.suite = benchmark_dict[task_suite_name]()
        self.task = self.suite.get_task(task_id)
        self.init_states = self.suite.get_task_init_states(task_id)
        self.instruction = translate_instruction(self.task.language)
        self._ep_idx = 0

        bddl_file = os.path.join(
            get_libero_path("bddl_files"),
            self.task.problem_folder, self.task.bddl_file,
        )
        env_kwargs = {
            "bddl_file_name": bddl_file,
            "camera_heights": image_size,
            "camera_widths": image_size,
        }
        if has_renderer:
            env_kwargs["has_renderer"] = True
        self.env = OffScreenRenderEnv(**env_kwargs)
        self.env.seed(seed)
        self._last_image = None

    @property
    def action_dim(self):
        return 7

    def _extract_obs(self, raw):
        image = np.ascontiguousarray(raw["agentview_image"][::-1])
        self._last_image = image
        ee_pos = raw["robot0_eef_pos"].astype(np.float32)
        ee_ori = quat2axisangle(raw["robot0_eef_quat"]).astype(np.float32)
        gripper = raw["robot0_gripper_qpos"].astype(np.float32)[:1]
        proprio = np.concatenate([ee_pos, ee_ori, gripper])
        return {"image": image, "proprio": proprio, "instruction": self.instruction}

    def reset(self, episode_idx=None):
        self.env.reset()
        idx = episode_idx if episode_idx is not None else self._ep_idx
        idx = idx % len(self.init_states)
        raw = self.env.set_init_state(self.init_states[idx])
        self._ep_idx += 1
        for _ in range(SETTLE_STEPS):
            raw, _, _, _ = self.env.step(DUMMY_ACTION)
        return self._extract_obs(raw)

    def step(self, action):
        raw, reward, done, info = self.env.step(action)
        obs = self._extract_obs(raw)
        info["success"] = self.env.check_success()
        return obs, reward, done, info

    def render(self):
        if self._last_image is not None:
            import cv2
            cv2.imshow("LIBERO", self._last_image[:, :, ::-1])
            cv2.waitKey(1)

    def close(self):
        self.env.close()
