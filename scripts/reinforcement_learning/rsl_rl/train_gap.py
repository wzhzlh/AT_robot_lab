"""DogW1 静态沟壑，Flat 热启动、分段训练和独立回放。"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=160)
parser.add_argument("--seed", type=int, default=4827)
parser.add_argument("--blocks", type=int, default=1, help="每段 200 轮，0 表示只回放")
parser.add_argument("--resume", type=Path)
parser.add_argument("--jitter", action="store_true", help="在起台中心加入 ±2 cm 平移和 ±3° 航向扰动")
parser.add_argument("--trace", action="store_true")
parser.add_argument("--refresh_elevation", action="store_true", help="使用新版同尺寸高程图续训，保留原桩心或沟沿")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.num_envs % 20 or args.blocks < 0:
    parser.error("环境数量须为 20 的正整数倍，训练段数须非负")
app = AppLauncher(args).app

import gymnasium as gym
import torch
import numpy as np
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab.utils.io import dump_yaml
import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations


@torch.inference_mode()
def replay(runner, seed, folder):
    env = runner.env
    raw = env.unwrapped
    cmd = raw.command_manager.get_term("base_velocity")
    raw.seed(seed)
    obs, _ = env.reset()
    policy = runner.get_inference_policy()
    active = torch.ones_like(cmd.flat)
    passed = torch.zeros_like(active)
    end = torch.zeros_like(cmd.tick)
    data = cmd.robot.data
    trajectory = []
    for step in range(raw.max_episode_length):
        state = torch.cat((data.root_pos_w-raw.scene.env_origins, data.root_quat_w, data.joint_pos,
                           (data.body_pos_w[:, cmd.feet]-raw.scene.env_origins[:, None]).flatten(1),
                           data.projected_gravity_b, cmd.target), 1)
        trajectory.append(state)
        obs, _, done, _ = env.step(policy(obs))
        passed |= active & raw.termination_manager.get_term("gap_goal")
        end[active] = step+1
        active &= ~done.bool()
        if not (active & ~cmd.flat).any():
            break
    n = int((~cmd.flat).sum())
    assert n*20 == raw.num_envs*13 and "contact_forces" not in raw.scene.sensors
    states = torch.stack(trajectory)[:, :n].cpu().numpy()
    stops = end[:n].cpu().numpy()
    ok = passed[:n].cpu().numpy()
    iteration = runner.current_learning_iteration
    if args.trace:
        for j in range(0, len(states), 10):
            valid = stops > j
            if valid.any():
                print("[轨迹]", j, int(valid.sum()), np.round(states[j, valid][:, [0,1,2,23,26,29,32,25,28,31,34,35,36]].mean(0), 3).tolist(), flush=True)
    np.savez_compressed(folder/f"replay_{iteration}_{seed}.npz", states=states, stops=stops, passed=ok,
                        joints=data.joint_names)
    result = dict(iteration=iteration, seed=seed, passed=int(ok.sum()), episodes=n,
                  seconds=np.round(stops*raw.step_dt, 2).tolist())
    result.update(jitter=args.jitter, self_collisions=raw.cfg.scene.robot.spawn.articulation_props.enabled_self_collisions,
                  flat_episodes=raw.num_envs-n, flat_early_ends=int((~active & cmd.flat).sum()))
    print("[回放结果]", folder, iteration, seed, int(ok.sum()), "/", n, flush=True)
    with (folder/"results.jsonl").open("a") as f:
        f.write(json.dumps(result)+"\n")
    return ok.mean()


def main():
    task = "RobotLab-Isaac-Velocity-Gap-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    cfg.scene.num_envs, cfg.seed, cfg.sim.device = args.num_envs, args.seed, args.device
    cfg.start_jitter = args.jitter
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    folder = Path("logs/rsl_rl") / agent.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True)
    print("[沟壑]", folder, flush=True)
    dump_yaml(str(folder/"params/env.yaml"), cfg)
    dump_yaml(str(folder/"params/agent.yaml"), agent)
    env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
                           num_one_step_obs=agent.policy.num_one_step_obs, history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), log_dir=str(folder), device=args.device)
        checkpoint = args.resume or Path("logs/rsl_rl/atdog_dog_w1_flat_him/Flat/model_7600.pt")
        runner.load(str(checkpoint), weights_only=not args.resume, refresh_elevation=args.refresh_elevation)
        (folder/"source.txt").write_text(str(checkpoint))
        model = runner.alg.actor_critic
        model.estimator.encoder.requires_grad_(False)
        model.actor.requires_grad_(False)
        weight = model.actor[0].weight
        width = weight.shape[1] - model.terrain_latent_dim
        weight.requires_grad_(True)
        weight.register_hook(lambda grad: torch.nn.functional.pad(grad[:, width:], (width, 0)))
        replay(runner, args.seed+10000, folder)
        for block in range(args.blocks):
            env.unwrapped.seed(args.seed + block)
            with torch.inference_mode():
                env.reset()
            print("[开始训练]", block+1, flush=True)
            runner.learn(num_learning_iterations=200)
            rate = replay(runner, args.seed+10001+2*block, folder)
            second = replay(runner, args.seed+10002+2*block, folder)
            if min(rate, second) >= .95:
                break
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()
