"""从冻结的 HIM 教师蒸馏 DogW1 跳沟壑策略，并导出可独立推理的学生。"""

import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--resume", type=Path, help="从训练状态恢复，步数为本次追加的步数")
parser.add_argument("--seed", type=int, default=43)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.steps < 1 or not args.teacher.is_file():
    parser.error("请指定有效的 Teacher 和正训练步数")
app = AppLauncher(args).app

import gymnasium as gym
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
from robot_lab.him.stones_student import StonesStudent
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import (
    StonesLidar, SCAN_HZ, MEMORY_S, POINTS_PER_SCAN, CROP_M,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import GAP_BOXES


def train():
    task = "RobotLab-Isaac-Velocity-Gap-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions, history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    out = Path("logs/rsl_rl/atdog_dog_w1_gap_student") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    try:
        with SummaryWriter(str(out)) as writer:
            runner = HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
            runner.load(str(args.teacher), inference=True)
            teacher = runner.alg.actor_critic.eval().requires_grad_(False)
            torch.manual_seed(args.seed)
            student = StonesStudent(teacher, direct=True).to(env.device)
            optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=.001)
            start = 0
            if args.resume:
                state = torch.load(args.resume, weights_only=True, map_location=env.device)
                if state.get("direct") is not True:
                    raise ValueError("旧残差学生不能恢复为直接动作学生，请从 Teacher 重新蒸馏")
                if state["teacher"] != str(args.teacher.resolve()):
                    raise ValueError("恢复蒸馏时 Teacher 必须一致")
                student.load_state_dict(state["student"])
                optimizer.load_state_dict(state["optimizer"])
                start = state["step"]
            print(f"学生输出目录 {out}", flush=True)
            metadata = dict(teacher=str(args.teacher.resolve()), seed=args.seed, num_envs=args.num_envs,
                            steps=args.steps, start=start, history_dim=teacher.num_actor_obs,
                            history_order=agent.policy.history_order, inputs=["history", "lidar_elevation"],
                            actions=teacher.num_actions, terrain="gap", grid=cfg.stones_elevation_contract, sensor="MID-360",
                            scan_hz=SCAN_HZ, points_per_scan=POINTS_PER_SCAN, memory_s=MEMORY_S,
                            map_radius_m=CROP_M, vertical_fov_deg=[-7, 52], horizontal_fov_deg=360,
                            mount="base_aligned", requires_stones_controller=False, action_mode="direct_joint_targets_normalized")
            (out / "student.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
            history = env.get_observations()
            raw = env.unwrapped
            lidar = StonesLidar(env.num_envs, env.device, raw.step_dt, args.seed + 1000, boxes=GAP_BOXES)
            dones = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
            local_map = env.critic_term_slices["local_elevation"]
            # 保存混合轨迹的旧样本，避免连续的同一摆动相位覆盖已经学过的状态。
            capacity = 256
            replay = None
            for i in range(1, args.steps + 1):
                step = start + i
                with torch.no_grad():
                    scan = lidar.observe(raw, dones)
                    critic = env.get_critic_observations()
                    target = teacher.act_inference(history, critic)
                    latent = teacher.terrain_encoder(critic[:, local_map])
                    samples = (history, scan, target, latent)
                    if replay is None:
                        replay = [x.new_empty((capacity * env.num_envs, *x.shape[1:])) for x in samples]
                    offset = ((i - 1) % capacity) * env.num_envs
                    for buffer, sample in zip(replay, samples):
                        buffer[offset:offset + env.num_envs].copy_(sample)
                    idx = torch.randint(min(i, capacity) * env.num_envs, (384,), device=env.device)
                    hist, maps, labels, features = [torch.cat((x, b[idx]), 0) for x, b in zip(samples, replay)]
                actions, encoded = student.encode(hist, maps)
                mse = nn.functional.mse_loss(actions, labels)
                latent_loss = nn.functional.mse_loss(encoded, features)
                loss = mse + .25 * latent_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                probability = max(0., 1. - 2 * i / args.steps) if not start else 0.
                with torch.no_grad():
                    mask = torch.rand(env.num_envs, 1, device=env.device) < probability
                    control = torch.where(mask, target, actions[:env.num_envs])
                    history, _, dones, _ = env.step(control)
                if i == 1 or step % 50 == 0 or i == args.steps:
                    values = {"action_mse": mse.item(), "latent_mse": latent_loss.item(),
                              "coverage": scan[:, 1].mean().item(), "teacher_ratio": probability}
                    for key, value in values.items():
                        writer.add_scalar("distillation/" + key, value, step)
                    print(f"蒸馏 {step} {values}", flush=True)
                if step % 500 == 0 or i == args.steps:
                    scripted = torch.jit.script(student.eval())
                    with torch.no_grad():
                        torch.testing.assert_close(scripted(hist[:4], maps[:4]), student(hist[:4], maps[:4]))
                    scripted.save(str(out / f"student_{step}.pt"))
                    torch.save(dict(direct=True, student=student.state_dict(), optimizer=optimizer.state_dict(),
                                    teacher=metadata["teacher"], step=step), out / "training.pt")
                    student.train()
    finally:
        env.close()


try:
    train()
except BaseException:
    traceback.print_exc()
    raise
finally:
    app.close()
