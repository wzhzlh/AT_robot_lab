"""检查普通 Stones 的 Flat 热启动、地图输入、动作映射及落脚效果。"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", default="logs/rsl_rl/atdog_dog_w1_flat_him/Flat/model_7600.pt")
parser.add_argument("--steps", type=int, default=250)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import robot_lab.tasks
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
from robot_lab.him.exporter import _policy_exporter


def main():
    task = "RobotLab-Isaac-Velocity-Stones-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    cfg.scene.num_envs = 20
    cfg.sim.device = args.device
    cfg.seed = 42
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions, num_one_step_obs=59,
                           history_order=agent.policy.history_order,
                           estimator_target_term_names=agent.policy.estimator_target_term_names)
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), device=args.device)
        runner.load(args.checkpoint, weights_only=True)
        policy = runner.get_inference_policy()
        exported = torch.jit.script(_policy_exporter(runner.alg.actor_critic, None)).to(args.device)
        raw = env.unwrapped
        cmd = raw.command_manager.get_term("base_velocity")
        assert not cfg.actions.joint_pos.planner_single_leg and cfg.actions.joint_vel.stone_max_wheel_speed is None
        stone = ~cmd.flat
        assert stone.sum() == 13
        with torch.inference_mode():
            sizes = cmd.box[stone, 8:14, 2].clone()
            obs, _ = env.reset()
            assert not torch.equal(sizes, cmd.box[stone, 8:14, 2])
            assert not cmd.centers[cmd.flat].any()
            assert not (cmd.box[cmd.flat, :, 4] > 0).any()
            torch.testing.assert_close(cmd.box[stone, 8:14, :2], cmd.centers[stone, :, :2])
            torch.testing.assert_close(env.get_critic_observations()[:, -26:-8], cmd.centers.flatten(1))
            print("[probe] sizes", cmd.box[stone, 8:14, 2].unique().tolist(), flush=True)
        seen = torch.zeros_like(stone)
        with torch.inference_mode():
            for i in range(args.steps):
                action = policy(obs)
                assert torch.isfinite(action).all()
                if i % 25 == 0:
                    critic = env.get_critic_observations()
                    torch.testing.assert_close(action, exported(obs, critic[:, 62:-26].reshape(-1, 4, 96, 64), critic[:, -26:-8].reshape(-1, 6, 3), critic[:, -8:]))
                    pos = cmd.robot.data.root_pos_w - raw.scene.env_origins
                    print("[probe]", i, "xyz", pos[stone].mean(0).tolist(),
                          "speed", cmd.vel_command_b[stone, 0].mean().item(),
                          "gap/end", cmd.lidar.gap[0].item(), cmd.lidar.exit[0].item(),
                          "contact", cmd.loaded()[stone].float().mean().item(),
                          "target", cmd.target[0].tolist(), "hits", cmd.visited.sum().item(), flush=True)
                assert not cmd.plan.active[cmd.flat].any()
                seen |= cmd.plan.active
                obs, _, _, _ = env.step(action)
        print("[probe] current window: episodes, successes, floor", cmd.recent.tolist(), flush=True)
        print("[probe] target coverage", int(seen.sum()), "/13", flush=True)
        assert seen.any(), "没有发布单步目标"
    finally:
        env.close()


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
