"""按电机更新频率记录教师闭环样本，保留教师自身的残差历史。"""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=384)
parser.add_argument("--seed", type=int, default=43)
parser.add_argument("--pitch", type=float, default=35.)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_lidar import StonesLidar

task = "RobotLab-Isaac-Velocity-Stones-ATDog-DogW1-v0"
cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
cfg.seed = args.seed
cfg.scene.num_envs = args.num_envs
cfg.sim.device = args.device
cfg.commands.base_velocity.debug_vis = False
cfg.observations.policy.history_length = agent.policy.history_length
cfg.observations.policy.flatten_history_dim = True
align_him_critic_observations(cfg, agent)
env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
    history_order=agent.policy.history_order, estimator_target_term_names=agent.policy.estimator_target_term_names)
try:
    runner = HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
    runner.load(args.teacher, inference=True)
    policy = runner.get_inference_policy()
    raw = env.unwrapped
    cmd = raw.command_manager.get_term("base_velocity")
    robot = raw.scene["robot"]
    data = robot.data
    legs = raw.action_manager.get_term("joint_pos")
    wheels = raw.action_manager.get_term("joint_vel")
    ids = legs._joint_ids + wheels._joint_ids
    lidar = StonesLidar(raw.num_envs, env.device, raw.step_dt, args.seed + 1000, pitch_deg=args.pitch)
    states, maps = [], []
    apply = wheels.apply_actions

    def record():
        apply()
        q = data.joint_pos[:, legs._joint_ids] - legs._offset
        a = (data.joint_pos_target[:, legs._joint_ids] - legs._offset) / legs._scale
        v = data.joint_vel_target[:, wheels._joint_ids] / wheels._scale
        xyz = data.root_pos_w - raw.scene.env_origins
        states.append(torch.cat((cmd.reference_x()[:, None], xyz, data.heading_w[:, None],
                       data.root_ang_vel_b, data.projected_gravity_b, q, data.joint_vel[:, ids], a, v,
                       cmd.physics_ticks[:, None], cmd.speed[:, None]), 1).cpu())

    wheels.apply_actions = record
    obs = env.get_observations()
    done = torch.ones_like(cmd.flat)
    with torch.inference_mode():
        for i in range(480):
            maps.append(lidar.observe(raw, done).half().cpu())
            obs, _, done, _ = env.step(policy(obs))
            if i % 100 == 0:
                print("采集", i, flush=True)
    torch.save(dict(states=torch.stack(states), maps=torch.stack(maps), pitch=args.pitch,
                    teacher=args.teacher, seed=args.seed), args.output)
finally:
    env.close()
    app.close()
