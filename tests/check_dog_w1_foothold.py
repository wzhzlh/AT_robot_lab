"""独立感知学生闭环测试。教师规划器只存在于原环境的奖励统计中，不给学生提供动作或输入。"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", default="logs/rsl_rl/atdog_dog_w1_stones_student/foothold02/support.pt")
parser.add_argument("--num_envs", type=int, default=80)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--layout", choices=["normal", "mirror", "random", "missing", "floor", "shift"], default="random"
)
parser.add_argument("--missing_index", type=int, default=1, choices=range(1, 7))
parser.add_argument("--trace", action="store_true")
parser.add_argument("--max_steps", type=int, default=490)
parser.add_argument("--speed", type=float, choices=[0.0, 0.39], default=0.39)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab.utils.math import quat_from_euler_xyz
import robot_lab.tasks
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_foothold import (
    FootholdController,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import (
    StonesLidar,
    StonesLidarMarkers,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_layout import (
    STONE_XY,
    FLOOR_Z,
    HEIGHT,
    END_X,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_goal_math import goal_valid


def evaluate():
    task = "RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = n = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = dev = args.device
    cfg.commands.base_velocity.debug_vis = False
    cfg.actions.joint_pos.planner_support_action_scale = 0.0
    cfg.actions.joint_vel.stone_wheel_residual_scale = 0.0
    cfg.episode_length_s = 12.0
    if args.layout == "floor":
        cfg.scene.start_platform.spawn.size = (6.0, 6.0, HEIGHT)
        cfg.scene.start_platform.init_state.pos = (1.55, 0.0, FLOOR_Z + HEIGHT / 2)
        cfg.scene.end_platform.init_state.pos = (3.1, 0.0, -1.0)
    env = gym.make(task, cfg=cfg)
    raw = env.unwrapped
    try:
        env.reset()
        cmd = raw.command_manager.get_term("base_velocity")
        robot = raw.scene["robot"]
        data = robot.data
        origins = raw.scene.env_origins
        legs = raw.action_manager.get_term("joint_pos")
        sensor = raw.scene.sensors["contact_forces"]
        contacts = sensor.find_bodies([leg + "_foot" for leg in ("FL", "FR", "RL", "RR")], preserve_order=True)[0]
        stones = ~cmd.flat
        idx = int(stones.nonzero()[0, 0])
        # 以下为场景和评分真值。学生只接收扫描、相对里程计、机身姿态、四轮位置和接触。
        centers = torch.tensor(STONE_XY, device=dev).repeat(n, 1, 1)
        if args.layout == "mirror":
            centers[:, :, 1].neg_()
        if args.layout == "shift":
            centers[:, [1, 3], 0] += 0.05
        if args.layout == "random":
            centers[:, :, 0] += torch.empty_like(centers[:, :, 0]).uniform_(-0.03, 0.03)
            centers[:, :, 1] *= torch.where(torch.rand(n, 1, device=dev) > 0.5, 1.0, -1.0)
            centers[:, :, 1] += torch.empty_like(centers[:, :, 1]).uniform_(-0.018, 0.018)
            pose = data.root_pose_w.clone()
            pose[stones, 0] = origins[stones, 0] + torch.empty_like(pose[stones, 0]).uniform_(0.15, 0.31)
            pose[stones, 1] = origins[stones, 1] + torch.empty_like(pose[stones, 1]).uniform_(-0.045, 0.045)
            yaw = torch.empty_like(pose[stones, 0]).uniform_(-0.09, 0.09)
            pose[stones, 3:] = quat_from_euler_xyz(yaw * 0, yaw * 0, yaw)
            robot.write_root_pose_to_sim(pose)
        boxes = [(1.55, 0.0, 8.0, 0.0, FLOOR_Z)]
        if args.layout == "floor":
            boxes.append((1.55, 0.0, 6.0, FLOOR_Z, FLOOR_Z + HEIGHT))
        else:
            boxes.extend([(a, 0.0, 1.2, FLOOR_Z, FLOOR_Z + HEIGHT) for a in (0.0, END_X)])
        for j in range(centers.size(1)):
            body = raw.scene[f"stone_{j+1}"]
            pose = body.data.root_pose_w.clone()
            pose[:, :2] = origins[:, :2] + centers[:, j]
            if args.layout == "floor" or (args.layout == "missing" and j == args.missing_index - 1):
                pose[:, 2] = -1.0
            else:
                boxes.append((centers[:, j, :1], centers[:, j, 1:], 0.20, FLOOR_Z, FLOOR_Z + HEIGHT))
            body.write_root_pose_to_sim(pose)
        # 仅用于环境内的实际触桩判定。
        cmd.planner.centers = centers[:, None]
        lidar = StonesLidar(n, dev, raw.step_dt, args.seed + 1000, boxes=boxes)
        overlay = None if args.headless else StonesLidarMarkers(idx)
        model = torch.jit.load(args.checkpoint, map_location=dev).eval()
        controller = FootholdController(raw, model, lidar.offset)
        student = controller.planner
        initial = data.root_pos_w - origins
        desired = torch.full((n,), args.speed, device=dev)
        zero = torch.zeros(n, 16, device=dev)
        reset = torch.ones_like(stones)
        active = stones.clone()
        success = torch.zeros_like(stones)
        visited = torch.zeros_like(centers[:, :, 0], dtype=torch.bool)
        hold = torch.zeros(n, device=dev)
        peak = torch.zeros_like(hold)
        final_steps = torch.zeros_like(hold)
        final_x = torch.zeros_like(hold)
        stopped = torch.zeros_like(active)
        fall = torch.zeros_like(active)
        unsafe = torch.zeros_like(active)
        swung = torch.zeros_like(active)

        with torch.inference_mode():
            for step in range(args.max_steps):
                grid = lidar.observe(raw, reset)
                if overlay is not None:
                    overlay.draw(lidar, raw, grid)
                controller.observe(grid, reset, desired)
                pos = data.root_pos_w - origins
                wheels = data.body_pos_w[:, legs._feet] - origins[:, None]
                contact = sensor.data.net_forces_w[:, contacts, 2] > 2.0
                peak = torch.where(active, torch.maximum(peak, pos[:, 0] - initial[:, 0]), peak)
                hit = (wheels[:, :, None, :2] - centers[:, None]).abs().amax(3) < 0.10
                hit &= ((wheels[:, :, 2] - FLOOR_Z - HEIGHT - 0.0765).abs() < 0.025)[:, :, None]
                if args.layout == "floor":
                    hit.zero_()
                elif args.layout == "missing":
                    hit[:, :, args.missing_index - 1] = False
                visited |= (hit & contact[:, :, None] & active[:, None, None]).any(1)
                goal = goal_valid(
                    pos[:, :2],
                    wheels[:, :, :2],
                    contact,
                    data.root_lin_vel_w,
                    data.root_ang_vel_w,
                    data.projected_gravity_b[:, 2],
                    END_X,
                    1.2,
                )
                hold = torch.where(goal & visited.all(1) & active, hold + raw.step_dt, 0.0)
                success |= hold >= 0.30
                if args.trace and step % 20 == 0:
                    if step in (20, 80):
                        print(
                            "候选",
                            student.map.xy[idx][student.map.hits[idx] > 1].tolist(),
                            "已观测",
                            bool(student.map.known[idx]),
                            flush=True,
                        )

                    def vals(v):
                        return [round(f, 3) for f in v[idx].flatten().tolist()]

                    print(
                        "轮迹",
                        step,
                        "xyz",
                        vals(pos),
                        "参考",
                        vals(student.x),
                        "触地",
                        vals(contact),
                        "边缘",
                        vals(student.map.edge),
                        vals(student.map.end),
                        "落点",
                        vals(student.land),
                        "可达",
                        vals(student.ok),
                        "迈步",
                        vals(student.count),
                        "暂停",
                        vals(student.pause),
                        flush=True,
                    )
                final_steps[active] = student.count.sum(1)[active]
                final_x[active] = pos[:, 0][active]
                stopped |= student.stopped & active
                unsafe |= active & (student.in_air.sum(1) > 1)
                swung |= active & student.in_air.any(1)
                _, _, terminated, truncated, _ = env.step(zero)
                fall |= active & raw.termination_manager.get_term("floor_contact")
                reset = terminated | truncated
                success |= active & raw.termination_manager.get_term("stones_goal") & visited.all(1)
                active &= ~reset & ~success
                if not active.any():
                    break
            print(
                "首回合换步数分布",
                torch.bincount(final_steps[stones].long()).tolist(),
                "终点附近",
                int((stones & (final_x > 2.9)).sum()),
                "触底",
                int(fall.sum()),
                "发生起摆",
                int(swung.sum()),
                "同时规划多腿",
                int(unsafe.sum()),
                flush=True,
            )
            print(
                "结果",
                args.layout,
                "过桩",
                int(success.sum()),
                "/",
                int(stones.sum()),
                "踩齐",
                int(visited.all(1)[stones].sum()),
                "停步",
                int(stopped.sum()),
                "前进中位",
                float(peak[stones].median()),
                "踩桩数",
                torch.bincount(visited[stones].sum(1), minlength=7).tolist(),
                flush=True,
            )
    finally:
        env.close()


try:
    evaluate()
finally:
    app.close()
