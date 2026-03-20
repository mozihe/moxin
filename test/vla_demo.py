import argparse
import time

import numpy as np
import torch

from test.vla_test import (
    ActionChunkExecutor, is_libero, make_env,
    build_image_token, load_vla_model, _predict_chunk,
)


def run_episode(model, tokenizer, norm_stats, env, executor, args, device, render=False):
    N = args.num_obs_frames
    img_token = build_image_token(model.image_special_token, N)

    obs = env.reset()
    executor.reset()
    obs_history = []
    total_reward = 0.0
    inference_times = []

    for step in range(args.horizon):
        obs_history.append(obs)
        if len(obs_history) > N:
            obs_history.pop(0)

        if executor.needs_new_chunk:
            t0 = time.time()
            chunk = _predict_chunk(model, tokenizer, norm_stats, obs_history, img_token, args, device)
            inference_times.append(time.time() - t0)
            executor.update(chunk)

        action = executor.get_action()
        obs, reward, done, info = env.step(action)
        total_reward += reward
        if render:
            env.render()
        if done:
            break

    success = info.get("success", False)
    avg_infer = np.mean(inference_times) * 1000 if inference_times else 0
    return success, total_reward, step + 1, avg_infer


def demo(args):
    if not args.checkpoint:
        args.checkpoint = f"out/vla_{args.task}.pth"
    if not args.norm_stats:
        args.norm_stats = f"out/norm_stats_{args.task}.pt"

    if args.horizon <= 0:
        args.horizon = 300 if is_libero(args.task) else 200

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, norm_stats = load_vla_model(
        args.checkpoint, args.norm_stats, device, args.action_chunk_size,
    )
    render = not args.no_render
    executor = ActionChunkExecutor(
        chunk_size=args.action_chunk_size,
        execute_horizon=args.execute_horizon,
        decay=args.blend_decay,
    )

    print(f"Task: {args.task}  Render: {render}")
    print(f"Press Ctrl+C to stop\n")

    ep = 0
    successes = []
    use_libero = is_libero(args.task)
    if use_libero:
        from libero.libero import benchmark
        n_tasks = benchmark.get_benchmark_dict()[args.task]().n_tasks
    else:
        n_tasks = 1

    env = None
    try:
        while True:
            tid = args.task_id if args.task_id >= 0 else (ep % n_tasks if use_libero else 0)
            if env is not None:
                env.close()
            env = make_env(args.task, task_id=tid, image_size=224,
                           horizon=args.horizon, has_renderer=render)

            ep += 1
            success, reward, steps, avg_ms = run_episode(
                model, tokenizer, norm_stats, env, executor, args, device,
                render=render,
            )
            successes.append(success)
            rate = np.mean(successes)
            label = f"{args.task}[{tid}]" if use_libero else args.task
            print(
                f"[{ep:>4d}] {label}  success={success}  reward={reward:>7.2f}  "
                f"steps={steps:>3d}  infer={avg_ms:.0f}ms  "
                f"cumulative={rate:.1%} ({sum(successes)}/{ep})"
            )
    except KeyboardInterrupt:
        pass

    if env is not None:
        env.close()
    if successes:
        print(f"\n{'=' * 50}")
        print(f"Task: {args.task}  Total Episodes: {ep}")
        print(f"Success Rate: {np.mean(successes):.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=-1)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--norm_stats", type=str, default="")
    parser.add_argument("--horizon", type=int, default=0)
    parser.add_argument("--action_chunk_size", type=int, default=16)
    parser.add_argument("--execute_horizon", type=int, default=2)
    parser.add_argument("--num_obs_frames", type=int, default=2)
    parser.add_argument("--inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--blend_decay", type=float, default=0.2)
    parser.add_argument("--no_render", action="store_true")
    demo(parser.parse_args())
