"""固定前进、后退、横移、转向指令，评估同观测平地检查点。"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations


def evaluate():
    task = "RobotLab-Isaac-Velocity-StonesFlat-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    cfg.seed = 67
    cfg.scene.num_envs = 64
    cfg.sim.device = args.device
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions,
                           history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
        runner.load(args.checkpoint, inference=True)
        policy = runner.get_inference_policy()
        raw = env.unwrapped
        cmd = raw.command_manager.get_term("base_velocity")
        robot = raw.scene["robot"]
        sensor = raw.scene.sensors["contact_forces"]
        wheels, _ = sensor.find_bodies(".*_foot")
        targets = torch.tensor([[.5, 0., 0.], [-.5, 0., 0.], [0., .35, 0.], [0., 0., .6]],
                               device=env.device).repeat_interleave(16, dim=0)
        obs = env.get_observations()
        alive = torch.ones(64, dtype=torch.bool, device=env.device)
        travel = torch.zeros_like(targets)
        airborne = torch.zeros_like(targets[:, 0])
        samples = torch.zeros_like(airborne)
        for step in range(300):
            cmd.vel_command_b.copy_(targets)
            cmd.is_heading_env.zero_()
            cmd.is_standing_env.zero_()
            obs, _, done, _ = env.step(policy(obs))
            alive &= ~done.bool()
            if step >= 50:
                velocity = torch.cat((robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b[:, 2:]), dim=1)
                travel += velocity * alive[:, None]
                airborne += (sensor.data.current_contact_time[:, wheels] == 0).float().mean(1) * alive
                samples += alive
        measured = (travel / samples.clamp_min(1)[:, None]).reshape(4, 16, 3).median(1).values
        air = (airborne / samples.clamp_min(1)).reshape(4, 16).median(1).values
        survival = alive.reshape(4, 16).float().mean(1)
        speed = torch.stack((measured[0, 0], -measured[1, 0], measured[2, 1], measured[3, 2]))
        passed = (survival.min() >= .875 and (speed >= targets.reshape(4, 16, 3)[:, 0].abs().amax(1)*.6).all()
                  and air[:2].max() < .15 and air[2:].min() > air[:2].mean())
        print("前进、后退、横移、转向：存活率", survival.tolist(), "方向速度", speed.tolist(),
              "轮足离地比例", air.tolist(), flush=True)
        print("平地评估通过" if passed else "平地评估待改善", flush=True)
    finally:
        env.close()


try:
    evaluate()
finally:
    app.close()
