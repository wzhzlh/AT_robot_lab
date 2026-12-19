"""在同一组地形上复测 DogW1 的平地跟踪和上阶能力，只统计首回合。"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", action="append", required=True)
parser.add_argument("--num_envs", type=int, default=200)
parser.add_argument("--seed", type=int, default=137)
parser.add_argument("--step_height", type=float, default=0.13)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs % 20 or args.num_envs < 20 or not 0.04 <= args.step_height <= 0.13:
    parser.error("环境数需要为 20 的正整数倍，台阶高度范围为 0.04 到 0.13 m")
app = AppLauncher(args).app

import gymnasium as gym
import torch
import robot_lab.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations


@torch.inference_mode()
def evaluate(env, runner, checkpoint):
    runner.load(checkpoint, inference=True)
    policy = runner.get_inference_policy()
    raw = env.unwrapped
    raw.seed(args.seed)
    obs, _ = env.reset()
    flat = raw._stair_flat_mask.clone()
    assert int(flat.sum()) * 20 == args.num_envs * 7
    cmd = raw.command_manager.get_term("base_velocity")
    request = cmd.vel_command_b.clone()
    robot = raw.scene["robot"]
    data = robot.data
    names = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
    feet = robot.find_bodies(names, preserve_order=True)[0]
    sensor = raw.scene.sensors["contact_forces"]
    sensors = sensor.find_bodies(names, preserve_order=True)[0]
    alive = torch.ones_like(flat)
    peak = torch.zeros_like(request[:, 0])
    ascent = torch.zeros_like(peak)
    stable = torch.zeros_like(peak)
    reached = torch.zeros_like(flat)
    error = torch.zeros_like(request)
    count = torch.zeros_like(peak)
    support = torch.zeros_like(peak)
    # 最后一控制步会自动重置，取重置前的完整状态。
    for step in range(raw.max_episode_length - 1):
        actions = policy(obs)
        obs, rewards, done, _ = env.step(actions)
        assert torch.isfinite(actions).all() and torch.isfinite(rewards).all()
        alive &= ~done.bool()
        contact = sensor.data.current_contact_time[:, sensors] > 0
        x = data.root_pos_w[:, 0] - raw.scene.env_origins[:, 0]
        ground = raw.scene.sensors["height_scanner_base"].data.ray_hits_w[..., 2].median(1).values
        peak = torch.where(alive, torch.maximum(peak, x), peak)
        ascent = torch.where(
            alive & torch.isfinite(ground), torch.maximum(ascent, ground - raw.scene.env_origins[:, 2]), ascent
        )
        # 四轮越过最后一级，至少三轮承重且机身直立，连续维持 0.2 s。
        wheel_x = data.body_pos_w[:, feet, 0] - raw.scene.env_origins[:, 0:1]
        top = (
            alive & (wheel_x.min(1).values >= 3.0) & (contact.sum(1) >= 3) & (data.projected_gravity_b[:, 2] < -0.9)
        )
        stable = torch.where(top, stable + 1, 0.0)
        reached |= stable * raw.step_dt >= 0.2
        if step >= 50:
            velocity = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), 1)
            error += (velocity - request).abs() * alive[:, None]
            support += contact.float().mean(1) * alive
            count += alive
    print("复测", checkpoint, "单级高度", args.step_height, flush=True)
    print(
        "楼梯组",
        int((~flat).sum()),
        "爬升至少三级",
        int((~flat & alive & (ascent >= 2.9 * args.step_height)).sum()),
        "四轮登顶并保持",
        int((~flat & alive & reached).sum()),
        "提前终止",
        int((~flat & ~alive).sum()),
        "最远位置中位数",
        float(peak[~flat].median()),
        "最大爬升中位数",
        float(ascent[~flat].median()),
        flush=True,
    )
    print("平地组", int(flat.sum()), "提前终止", int((flat & ~alive).sum()), flush=True)
    for name, mask in (
        ("前进", request[:, 0] > 0.05),
        ("后退", request[:, 0] < -0.05),
        ("横移", request[:, 1].abs() > 0.05),
        ("转向", request[:, 2].abs() > 0.05),
        ("停车", request.abs().amax(1) < 0.05),
    ):
        group = flat & mask
        if group.any():
            frames = count[group].sum().clamp_min(1)
            print(
                name,
                int(group.sum()),
                "速度绝对误差均值 x/y/yaw",
                (error[group].sum(0) / frames).tolist(),
                "平均轮接触占比",
                float(support[group].sum() / frames),
                flush=True,
            )


def main():
    task = "RobotLab-Isaac-Velocity-Stairs-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.curriculum.terrain_levels = None
    # 固定测试时的地块行分布，避免训练课程起始等级影响对照。
    cfg.scene.terrain.max_init_terrain_level = 4
    cfg.scene.terrain.terrain_generator.sub_terrains["stairs"].step_height_range = (args.step_height, args.step_height)
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    env = HIMVecEnvWrapper(
        gym.make(task, cfg=cfg),
        clip_actions=agent.clip_actions,
        history_order=agent.policy.history_order,
        estimator_target_term_names=agent.policy.estimator_target_term_names,
    )
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
        for checkpoint in args.checkpoint:
            evaluate(env, runner, checkpoint)
    finally:
        env.close()


try:
    main()
finally:
    app.close()
