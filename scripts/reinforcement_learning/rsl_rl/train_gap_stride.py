"""逐轮过沟的独立 CEM 搜索、雷达蒸馏和闭环评估。"""

import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=46)
parser.add_argument("--reference", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--resume", type=Path)
parser.add_argument("--student", type=Path)
parser.add_argument("--distill", action="store_true")
parser.add_argument("--evaluate", action="store_true")
parser.add_argument("--front-epochs", type=int, default=0)
parser.add_argument("--fit-approach", action="store_true")
parser.add_argument("--approach", action="store_true")
parser.add_argument("--pitch", type=float, default=45.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
lead = 100 if args.approach else 0
start = -25 - lead
if args.distill and (not args.resume or args.student):
    parser.error("蒸馏需提供教师参数")
search = not (args.student or args.distill or args.evaluate)
if args.front_epochs and not (
    search and args.approach and args.resume and not args.fit_approach
):
    parser.error("前轮课程需要 --resume 和 --approach")
if args.fit_approach and not (args.approach and search):
    parser.error("接近标定需要 --approach 搜索模式")
if search and args.num_envs < 64:
    parser.error("搜索至少需要 64 个环境")
args.out.mkdir(exist_ok=True, parents=True)
app = AppLauncher(args).app
import torch
import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from gap_stride_policy import StrideStudent, controls, expand, edge
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import (
    StonesLidar,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import (
    GAP_BOXES,
)
from robot_lab.him import HIMVecEnvWrapper, align_him_critic_observations

task = "RobotLab-Isaac-Velocity-Gap-ATDog-DogW1-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
cfg.seed = args.seed
n = cfg.scene.num_envs = args.num_envs
device = cfg.sim.device = args.device
cfg.observations.policy.history_length = agent.policy.history_length
cfg.observations.policy.flatten_history_dim = True
align_him_critic_observations(cfg, agent)

cfg.terminations.gap_goal = None
cfg.rewards.gap_success = None
cfg.rewards.gap_progress = None
cfg.episode_length_s = 16.0
cfg.commands.base_velocity.ranges.lin_vel_x = (0.18, 0.18)
cfg.events.randomize_reset_base.params["pose_range"] = {
    k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")
}
cfg.events.randomize_reset_base.params["pose_range"]["x"] = (
    (0.18, 0.18) if args.approach else (0.54, 0.54)
)
for key in [
    "randomize_apply_external_force_torque",
    "randomize_rigid_body_mass_base",
    "randomize_rigid_body_mass_others",
    "randomize_com_positions",
    "randomize_actuator_gains",
    "randomize_push_robot",
]:
    setattr(cfg.events, key, None)
cfg.observations.policy.enable_corruption = False
env = HIMVecEnvWrapper(
    gym.make(task, cfg=cfg),
    clip_actions=agent.clip_actions,
    history_order=agent.policy.history_order,
    estimator_target_term_names=agent.policy.estimator_target_term_names,
)
raw = env.unwrapped

import numpy as np

data = raw.scene["robot"].data
sensor = raw.scene.sensors["contact_forces"]
names = [leg + "_foot" for leg in ("FR", "FL", "RR", "RL")]
feet, _ = raw.scene["robot"].find_bodies(names, preserve_order=True)
ids, _ = sensor.find_bodies(names, preserve_order=True)


def T(v):
    return torch.as_tensor(v, device=device, dtype=torch.float32)


# 前期在短距离接近场景标定的姿态反馈和轮速偏置，用于启动新搜索
seed_params = [
    82.415375,
    3.914967,
    77.03212,
    2.606005,
    3.789103,
    1.420719,
    54.48505,
    40.291187,
    3.205268,
    1.19943,
    0.853376,
    0.455457,
    0.165022,
    -0.497897,
    0.207803,
    0.670584,
    -2.310796,
    -0.50977,
    -0.163102,
    -0.034518,
    0.494467,
    0.161144,
    -0.328172,
    -0.744416,
    0.060804,
    -0.794318,
    0.584516,
    0.862967,
    -0.514549,
    1.354918,
    0.161399,
    0.190656,
    -0.311566,
    0.736835,
    -0.573165,
    -0.424652,
    -0.864587,
    0.656655,
    -2.50828,
    3.152761,
    -2.653258,
    -2.317472,
    -2.108367,
    -0.776136,
    1.898401,
    0.223634,
    -1.557006,
    0.925175,
    0.204212,
]
if args.resume:
    state = torch.load(args.resume, map_location=device, weights_only=True)
    a, mu = state["reference"], state["params"]
    if args.reference:
        a = T(np.load(args.reference))
elif not args.student:
    a, mu = T(np.load(args.reference or "stride3.npy")), T(seed_params)
dev = T(
    [3, 0.2, 3, 0.2, 1, 0.15, 3, 1, 0.2, 0.018, 0.015]
    + [0.32] * 10
    + [0.1] * 16
    + [0.62] * 12
)
if not args.student:
    if mu.numel() == 49:
        mu = torch.cat((mu, T([6, 4, 8, 6, 5, 4, 6]) if search else T([0] * 7)))
    dev = torch.cat((dev * 0.55, T([5] * 7)))
    if mu.numel() == 56:
        mu = torch.cat((mu, T([0] * 5)))
    dev = torch.cat((dev, T([0.25] * 5)))
    initial = mu.clone()
    if args.front_epochs:
        dev *= 0.3
        dev[14:20] = 0.85
        dev[49:53] = 3
        dev[56:] = 0.6
    if args.fit_approach:
        mu[49:56] = T([2, 1, 4, 3, 2, 2, 2])
        dev[:49] *= 0.12
        dev[49:56] = 2
        dev[56:] = 1.35
    table = a[(torch.arange(426 - start, device=device) + start).clamp_min(0)]
    table[:-start, 40:44] = 0
    if lead:
        table[:lead, 40:44] = 0.18 / 0.0765
        table[:lead, 44] = torch.arange(lead, device=device) * 0.0036 - 0.82
if args.student or args.distill:
    lidar = StonesLidar(
        n, device, raw.step_dt, args.seed + 1000, boxes=GAP_BOXES, pitch_deg=args.pitch
    )
if args.student:
    student = torch.jit.load(str(args.student), map_location=device).eval()
    if student.table.size(0) != 426 - start:
        raise ValueError(
            "请核对 --approach 设置，82 cm 接近使用此参数，46 cm 短距离实验省略"
        )
elif args.distill:
    policy = torch.stack([expand(mu[None], k)[0] for k in range(start, 426)])
    student = StrideStudent(table, policy).to(device)
    samples = []


def assess(b):
    # control step 采样。顺序要求前一轮落稳后下一轮才进入沟，记录接触丢失。
    if args.fit_approach:
        # 目标为短接近实验中成功轨迹的机身与支撑轮位置，限制减速后的俯仰振荡
        ref = T(
            [
                [-0.48, -0.02, -0.20, -0.72],
                [-0.49, -0.03, -0.17, -0.69],
                [-0.41, -0.04, -0.09, -0.61],
                [-0.31, -0.02, -0.07, -0.54],
                [-0.24, -0.02, -0.09, -0.45],
                [-0.19, -0.06, -0.08, -0.36],
                [-0.15, -0.06, -0.08, -0.33],
                [-0.13, -0.01, -0.08, -0.36],
                [-0.08, 0.02, -0.08, -0.37],
                [-0.01, 0.10, -0.08, -0.37],
            ]
        )
        err = (b[115:251:15, :, [0, 3, 6, 8]] - ref[:, None]).abs().mean((0, 2))
        sep = (b[190:, :, 6:8] - b[190:, :, 8:10]).amin((0, 2))
        speed = b[25:85, :, 14].mean(0)
        score = (
            -err * 1000 - (0.205 - sep).clamp(0, 0.06) * 240 - (speed - 0.18).abs() * 80
        )
        good = (b[-1, :, 7] > 0.4) & (b[-1, :, 11] < 0.09) & (b[-1, :, -1] > 0)
        score += good * 15 - (b[220:, :, 15:19].gt(0).sum(2) < 3).sum(0) * 0.6
        print(
            "接近误差/左前落岸/固定组",
            err[: n // 16].mean().item(),
            good.sum().item(),
            good[: n // 16].sum().item(),
            flush=True,
        )
        return score
    x, z, c = b[:, :, 6:10], b[:, :, 10:14], b[:, :, 15:19] > 0
    alive = b[:, :, -1] > 0
    order = [1, 0, 3, 2]
    inside = (x > 0.40) & (z > 0.065) & (z < 0.09) & c
    landed = inside[:, :, order]
    times = torch.arange(len(b), device=device)[:, None, None]
    land = torch.where(landed, times, len(b)).amin(0)
    enter = torch.where(x[:, :, order] > 0, times, len(b)).amin(0)
    ordered = (land[:, :-1] < enter[:, 1:]).all(1) & (land < len(b)).all(1)
    sep = (x[:, :, :2] - x[:, :, 2:]).amin((0, 2))
    support = c[lead + 95 :].sum(2)
    if front:
        landed = inside[-5:, :, :2].all((0, 2)) & alive[-1] & (land[:, 0] < enter[:, 1])
        ok = landed & (sep >= 0.20)
        missing = (support < 3).sum(0)
        print(
            "前轮到岸/轮距/三轮支撑/固定组",
            landed.sum().item(),
            ok.sum().item(),
            (ok & (missing == 0)).sum().item(),
            ok[: n // 16].sum().item(),
            flush=True,
        )
        err = (
            (b[-start + 94 :, :, 0] - table[-start + 94 : len(b), None, 44])
            .abs()
            .mean(0)
        )
        lateral = (b[-1, :, 1].abs() - 0.10).clamp_min(0)
        speed = b[25:85, :, 14].mean(0)
        return (
            landed * 80
            + ok * 100
            + ok * 180 * torch.exp(-missing * 0.17)
            - missing.clamp_max(30) * 2
            - (0.205 - sep).clamp(0, 0.15) * 500
            - err * 100
            - lateral * 150
            - (speed - 0.18).abs() * 220
        )
    stable = inside[-5:].all((0, 2)) & (b[-5:, :, 3:5].norm(dim=2) < 0.3).all(0)
    end = stable & alive[-1]
    clear = end & ordered & (sep >= 0.20)
    bridge = c[lead + 205 : lead + 285].all((0, 2))
    strict = clear & (support.amin(0) >= 3) & bridge
    # 第一次触岸不一定等于滚入安全区的时刻，单独核验接触切换。
    before = torch.where(c[:, :, order] & (times < enter), times, -1).amax(0)
    after = torch.where(c[:, :, order] & (times >= enter), times, len(b)).amin(0)
    depart = x[:, :, order].gather(0, before.clamp_min(0)[None])[0]
    touch = x[:, :, order].gather(0, after.clamp_max(len(b) - 1)[None])[0]
    margin = (
        (before >= 0)
        & (after < len(b))
        & (depart <= -0.04)
        & (touch >= 0.40)
        & (touch - depart >= 0.44)
    ).all(1)
    swing = (after[:, :-1] < before[:, 1:]).all(1)
    print(
        "再满足离落岸位置和摆动无重叠",
        (strict & margin & swing).sum().item(),
        flush=True,
    )
    if lead:
        print(
            "接近中段平均前进速度",
            b[25:85, :, 14].mean().item(),
            "压缩前航向合格",
            (b[lead + 53, :, 5].abs() < 0.05236).sum().item(),
            flush=True,
        )
    print(
        "到岸/顺序轮距/全程支撑及桥接/总数",
        end.sum().item(),
        clear.sum().item(),
        strict.sum().item(),
        n,
        flush=True,
    )
    if not search:
        return
    r = table
    err = (
        (b[:, :, 0] - r[:, None, 44]).abs()
        + (b[:, :, 1] - r[:, None, 49]).abs()
        + (b[:, :, 2] - 0.3).abs()
    )
    err += b[:, :, 3:6].abs().sum(2) * 0.4 + (x - r[:, None, 45:49]).abs().mean(2)
    err += (z - 0.0765 - r[:, None, 50:54] * 0.077).abs().mean(2) * 2
    score = (
        (torch.exp(-err * 4) * alive).sum(0) + end * 100 + clear * 250 + strict * 400
    )
    score -= (0.205 - sep).clamp(0, 0.12) * 1000 + (support < 3).sum(0) * 2
    score += 200 * clear * torch.exp(-(support < 3).sum(0).float() * 0.23)
    score += ((land < len(b)).float().cumprod(1)).sum(1) * 60
    # 每只轮分别评分，使尚未满足四轮约束的候选仍能得到有效反馈。
    margins = (
        (depart <= -0.04)
        & (touch >= 0.40)
        & (touch - depart >= 0.44)
        & (after < len(b))
    ).sum(1)
    score += clear * (margins * 90 + swing * 50) + strict * margin * swing * 600
    score -= 120 * (b[25:85, :, 14].mean(0) - 0.18).abs()
    return score


@torch.inference_mode()
def rollout(p):
    obs, _ = env.reset()
    if args.student:
        student.reset()
    active = torch.ones(n, device=device, dtype=torch.bool)
    trace = []
    origin = raw.scene.env_origins + T([1, 0, 0.4])
    for k in range(start, 140 if args.fit_approach else (195 if front else 426)):
        raw.command_manager.get_command("base_velocity")[:, 0] = 0.18
        g = data.projected_gravity_b
        if args.student or args.distill:
            grid = lidar.observe(raw, torch.full_like(active, k == start))
        if args.student:
            action = student(obs, grid)
        else:
            if search:
                z = raw.observation_manager.compute_group("critic")[
                    :, env.critic_term_slices["local_elevation"]
                ].reshape(n, 32, 20)
            else:
                z = env.get_critic_observations()[
                    :, env.critic_term_slices["local_elevation"]
                ].reshape(n, 32, 20)
            x, yaw = edge(z)
            h = table[k - start].expand(n, -1)
            dx = (h[:, 44] - x).clamp(-0.13, 0.13) * min(1.0, max(0.0, (410 - k) / 40))
            action = controls(h, expand(p, k), g, data.root_ang_vel_b, dx, yaw)
            if args.distill:
                keep = active & (data.projected_gravity_b[:, 2] < -0.90)
                samples.append(
                    (
                        grid[keep].half().cpu(),
                        torch.stack([dx[keep] * 20, yaw[keep] * 10], 1).cpu(),
                        torch.full_like(x[keep], k - start, dtype=torch.long).cpu(),
                    )
                )
        foot = data.body_pos_w[:, feet] - origin[:, None]
        active &= (
            (foot[:, :, 2].amin(1) > -0.06)
            & (g[:, 2] < -0.65)
            & (foot[:, :, 1].abs().amax(1) < 0.95)
        )
        trace.append(
            torch.cat(
                (
                    data.root_pos_w - origin,
                    g[:, :2],
                    data.heading_w[:, None],
                    foot[:, :, 0],
                    foot[:, :, 2],
                    data.root_lin_vel_w[:, :1],
                    sensor.data.current_contact_time[:, ids],
                    active[:, None],
                ),
                1,
            )
        )
        if search:
            raw.action_manager.process_action(action)
            for _ in range(cfg.decimation):
                raw.action_manager.apply_action()
                raw.scene.write_data_to_sim()
                raw.sim.step(render=False)
                raw.scene.update(dt=cfg.sim.dt)
        else:
            obs, _, done, _ = env.step(action)
            active &= ~done.bool()
    b = torch.stack(trace)
    b[-1, :, -1] = active
    return b


try:
    for epoch in range(args.epochs):
        front = search and epoch < args.front_epochs
        if args.front_epochs and epoch == args.front_epochs:
            dev[:20] *= 0.30
            dev[49:53] *= 0.25
            dev[53:56] = 2.5
            dev[37:49] = 0.52
            dev[56:] *= 0.3
        if args.student:
            p = None
        else:
            p = mu.repeat(n, 1)
            if search:
                p[n // 16 :] += torch.randn_like(p[n // 16 :]) * dev
        b = rollout(p)
        score = assess(b)
        if search:
            # 搜索均值不能复现单个候选。保存当轮最高分参数及其对应的真实轨迹。
            best = score.argmax()
            torch.save(
                dict(params=p[best].clone(), reference=a, trace=b[:, best].clone()),
                args.out / f"candidate_{epoch}.pt",
            )
            elite = p[score.topk(max(4, n // 14)).indices]
            mu = mu.lerp(elite.mean(0), 0.76)
            dev = dev.lerp(elite.std(0), 0.52)
            if front:
                mu[20:49] = initial[20:49]
                mu[53:56] = initial[53:56]
            torch.save(dict(params=mu, reference=a), args.out / f"teacher_{epoch}.pt")
        else:
            np.save(args.out / f"trace_{args.seed}_{epoch}.npy", b.cpu().numpy())
    if args.distill:
        grids, labels, idx = [torch.cat(s) for s in zip(*samples)]
        labels, idx = labels.to(device), idx.to(device)
        opt = torch.optim.AdamW(student.net.parameters(), lr=0.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=3000, eta_min=0.00003
        )
        for step in range(3000):
            j = torch.randint(len(idx), (512,))
            pred = student.predict(grids[j].to(device).float(), table[idx[j]])
            loss = torch.nn.functional.smooth_l1_loss(pred, labels[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            if step % 500 == 499:
                print("蒸馏", len(idx), step + 1, loss.item(), flush=True)
        torch.jit.script(student.eval().cpu()).save(str(args.out / "policy.pt"))
        (args.out / "stride.json").write_text(
            json.dumps(
                dict(
                    teacher=str(args.resume),
                    pitch_deg=args.pitch,
                    control_hz=50,
                    steps=426 - start,
                    experimental=True,
                    requires_external_skill_switch=True,
                    supports_stop_command=False,
                    initial_distance_m=0.82 if lead else 0.46,
                    inputs=["history", "lidar_elevation"],
                    grid=cfg.stones_elevation_contract,
                    reset="reset()",
                    actions=cfg.leg_joint_names + cfg.wheel_joint_names,
                ),
                indent=2,
            )
        )
finally:
    env.close()
    app.close()
