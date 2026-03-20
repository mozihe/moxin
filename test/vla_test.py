import argparse
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from model.moxin_vla_model import MoXinVLA
from model.utils import image2tensor

ROBOSUITE_TASKS = {"lift": "Lift"}


def is_libero(task):
    return task.startswith("libero_")


class ActionChunkExecutor:
    def __init__(self, chunk_size, execute_horizon, decay=0.1):
        self.chunk_size = chunk_size
        self.execute_horizon = execute_horizon
        self.decay = decay
        self.buffer = None
        self._step = 0

    def reset(self):
        self.buffer = None
        self._step = 0

    @property
    def needs_new_chunk(self):
        return self.buffer is None or self._step >= self.execute_horizon

    def update(self, new_chunk):
        if self.buffer is None:
            self.buffer = new_chunk.copy()
        else:
            remaining = self.buffer[self._step:]
            overlap_len = min(len(remaining), len(new_chunk))
            if overlap_len > 0:
                w = np.exp(-self.decay * np.arange(overlap_len))[:, None]
                blended = w * remaining[:overlap_len] + (1 - w) * new_chunk[:overlap_len]
                self.buffer = np.concatenate([blended, new_chunk[overlap_len:]], axis=0)
            else:
                self.buffer = new_chunk.copy()
        self._step = 0

    def get_action(self):
        idx = min(self._step, len(self.buffer) - 1)
        action = self.buffer[idx]
        self._step += 1
        return action


def postprocess_actions(chunk, gripper_idx=6, gripper_threshold=0.0):
    chunk[:, :gripper_idx] = np.clip(chunk[:, :gripper_idx], -1.0, 1.0)
    chunk[:, gripper_idx] = np.where(chunk[:, gripper_idx] > gripper_threshold, 1.0, -1.0)
    return chunk


def build_image_token(base_token, num_frames):
    if num_frames <= 1:
        return base_token
    return '\n'.join([base_token] * num_frames)


def prepare_inputs(obs_history, tokenizer, processor, image_special_token, device, proprio_stats=None):
    image_tensors = []
    for o in obs_history:
        t = image2tensor(Image.fromarray(o["image"]), processor)
        image_tensors.append(t)
    pixel_tensors = torch.cat(image_tensors, dim=0).unsqueeze(0).to(device)

    current = obs_history[-1]
    messages = [{"role": "user", "content": f"{image_special_token}{current['instruction']}"}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False)
    input_ids = tokenizer(prompt_text).input_ids
    input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)

    proprio = current["proprio"].astype(np.float32)
    if proprio_stats is not None:
        proprio = (proprio - proprio_stats['mean']) / proprio_stats['std']
    proprio = torch.tensor(proprio, dtype=torch.float32, device=device).unsqueeze(0)
    return input_ids, pixel_tensors, proprio


def load_vla_model(checkpoint, norm_stats_path, device, action_chunk_size=16):
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not os.path.exists(norm_stats_path):
        raise FileNotFoundError(f"Normalization stats not found: {norm_stats_path}")

    tokenizer = AutoTokenizer.from_pretrained('tokenizer/moxin_tokenizer')
    model = MoXinVLA(MoXinConfig(), action_chunk_size=action_chunk_size)
    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    raw = torch.load(norm_stats_path, map_location='cpu')
    norm_stats = {k: {sk: sv.numpy() for sk, sv in v.items()} for k, v in raw.items()}
    return model, tokenizer, norm_stats


def make_env(task, task_id=0, image_size=224, horizon=200, has_renderer=False):
    if is_libero(task):
        from envs.wrapper import LiberoVLAEnv
        return LiberoVLAEnv(task_suite_name=task, task_id=task_id,
                            image_size=image_size, has_renderer=has_renderer)
    from envs.wrapper import RobosuiteVLAEnv
    robosuite_name = ROBOSUITE_TASKS[task]
    return RobosuiteVLAEnv(task=robosuite_name, image_size=image_size,
                           horizon=horizon, has_renderer=has_renderer)


def _predict_chunk(model, tokenizer, norm_stats, obs_history, img_token, args, device):
    N = args.num_obs_frames
    history = obs_history if len(obs_history) >= N else [obs_history[0]] * (N - len(obs_history)) + obs_history
    input_ids, pixel_tensors, proprio = prepare_inputs(
        history, tokenizer, model.processor, img_token, device,
        proprio_stats=norm_stats.get('proprio'),
    )
    chunk = model.predict_actions(
        input_ids, pixel_tensors, proprio,
        num_steps=args.inference_steps,
        guidance_scale=args.guidance_scale,
    )[0].cpu().numpy()
    a_stats = norm_stats.get('action')
    if a_stats is not None:
        chunk = chunk * a_stats['std'] + a_stats['mean']
    return postprocess_actions(chunk)


def _run_episodes(model, tokenizer, norm_stats, env, args, device, num_episodes, img_token):
    executor = ActionChunkExecutor(chunk_size=args.action_chunk_size, execute_horizon=args.execute_horizon, decay=args.blend_decay)
    N = args.num_obs_frames
    results = []

    for ep in range(num_episodes):
        obs = env.reset()
        executor.reset()
        obs_history = []
        episode_reward = 0.0

        for step in range(args.horizon):
            obs_history.append(obs)
            if len(obs_history) > N:
                obs_history.pop(0)

            if executor.needs_new_chunk:
                chunk = _predict_chunk(model, tokenizer, norm_stats, obs_history, img_token, args, device)
                executor.update(chunk)

            action = executor.get_action()
            obs, reward, done, info = env.step(action)
            episode_reward += reward
            if done:
                break

        success = info.get("success", False)
        results.append({"success": success, "reward": episode_reward, "steps": step + 1})
        successes = sum(r["success"] for r in results)
        print(f"  Episode {ep + 1}/{num_episodes}  success={success}  "
              f"reward={episode_reward:.2f}  steps={step + 1}  "
              f"rate={successes}/{ep + 1}={successes / (ep + 1):.1%}")

    return results


def evaluate(args):
    if not args.checkpoint:
        args.checkpoint = f"out/vla_{args.task}.pth"
    if not args.norm_stats:
        args.norm_stats = f"out/norm_stats_{args.task}.pt"
    if args.horizon <= 0:
        args.horizon = 300 if is_libero(args.task) else 200
    if args.num_episodes <= 0:
        args.num_episodes = 20 if is_libero(args.task) else 50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, norm_stats = load_vla_model(
        args.checkpoint, args.norm_stats, device, args.action_chunk_size,
    )
    img_token = build_image_token(model.image_special_token, args.num_obs_frames)

    if is_libero(args.task):
        from libero.libero import benchmark
        suite = benchmark.get_benchmark_dict()[args.task]()
        n_tasks = suite.n_tasks
        task_ids = list(range(n_tasks)) if args.task_id < 0 else [args.task_id]

        all_results = {}
        for tid in task_ids:
            task_obj = suite.get_task(tid)
            print(f"\n[Task {tid}/{n_tasks}] {task_obj.language}")

            env = make_env(args.task, task_id=tid, image_size=224)
            results = _run_episodes(model, tokenizer, norm_stats, env, args, device,
                                    args.num_episodes, img_token)
            env.close()

            rate = np.mean([r["success"] for r in results])
            all_results[tid] = {"name": task_obj.language, "results": results, "rate": rate}
            print(f"  success: {sum(r['success'] for r in results)}/{len(results)} = {rate:.1%}")

        print(f"\n{'=' * 60}")
        print(f"Suite: {args.task}  Episodes/task: {args.num_episodes}")
        rates = [v["rate"] for v in all_results.values()]
        for tid, v in all_results.items():
            print(f"  Task {tid:>2d}: {v['rate']:.1%}  {v['name']}")
        print(f"\nOverall: {np.mean(rates):.1%}")
    else:
        env = make_env(args.task, image_size=224, horizon=args.horizon)
        results = _run_episodes(model, tokenizer, norm_stats, env, args, device,
                                args.num_episodes, img_token)
        env.close()

        successes = [r["success"] for r in results]
        rewards = [r["reward"] for r in results]
        print(f"\n{'=' * 50}")
        print(f"Task: {args.task}  Episodes: {args.num_episodes}")
        print(f"Success Rate: {np.mean(successes):.1%}")
        print(f"Avg Reward: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
        print(f"Avg Steps: {np.mean([r['steps'] for r in results]):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=-1)
    parser.add_argument("--num_episodes", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--norm_stats", type=str, default="")
    parser.add_argument("--action_chunk_size", type=int, default=16)
    parser.add_argument("--execute_horizon", type=int, default=4)
    parser.add_argument("--num_obs_frames", type=int, default=2)
    parser.add_argument("--inference_steps", type=int, default=10)
    parser.add_argument("--guidance_scale", type=float, default=1.5)
    parser.add_argument("--blend_decay", type=float, default=0.1)
    evaluate(parser.parse_args())
