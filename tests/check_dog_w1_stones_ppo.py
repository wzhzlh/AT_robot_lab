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
            assert not hasattr(cmd, "lidar") and not hasattr(cmd, "grid")
            assert "contact_forces" not in raw.scene.sensors and not hasattr(cmd, "contacts")
            assert not cfg.scene.robot.spawn.activate_contact_sensors
            assert cfg.terminations.illegal_contact is None
            assert cfg.rewards.contact_forces is None and cfg.rewards.undesired_contacts is None
            assert [cmd.robot.body_names[i] for i in cmd.feet] == ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
            hulls = cmd.wheel_hulls
            assert hulls.shape[0] == 4 and hulls.shape[2] == 3
            radii = hulls[:, :, :2].norm(dim=2).amax(1)
            widths = hulls[:, :, 2].amax(1) - hulls[:, :, 2].amin(1)
            torch.testing.assert_close(radii, torch.full_like(radii, .07876), atol=.001, rtol=0.)
            torch.testing.assert_close(widths, torch.full_like(widths, .044), atol=.001, rtol=0.)
            assert cmd.full_elevation.shape == (86, 24)
            assert (cmd.full_elevation == .20).sum() == 2 * 16**2 + 6 * 4**2
            pose = env.critic_term_slices["map_pose"]
            target = env.critic_term_slices["single_target"]
            torch.testing.assert_close(exported.terrain_encoder.centers, cmd.plan.points.reshape(1, -1))
            torch.testing.assert_close(exported.terrain_encoder.elevation, cmd.full_elevation)
            obs, _ = env.reset()
            assert (cmd.box[stone, 8:14, 2] == .20).all()
            assert not cmd.centers[cmd.flat].any()
            assert not (cmd.box[cmd.flat, :, 4] > 0).any()
            torch.testing.assert_close(cmd.box[stone, 8:14, :2], cmd.centers[stone, :, :2])
            assert not env.get_critic_observations()[cmd.flat, pose].any()
            print("[probe] sizes", cmd.box[stone, 8:14, 2].unique().tolist(), flush=True)
        seen = torch.zeros_like(stone)
        with torch.inference_mode():
            for i in range(args.steps):
                action = policy(obs)
                assert torch.isfinite(action).all()
                if i % 25 == 0:
                    critic = env.get_critic_observations()
                    torch.testing.assert_close(action, exported(obs, critic[:, pose], critic[:, target]))
                    pos = cmd.robot.data.root_pos_w - raw.scene.env_origins
                    torch.testing.assert_close(critic[stone, pose][:, :3], pos[stone])
                    print("[probe]", i, "xyz", pos[stone].mean(0).tolist(),
                          "speed", cmd.vel_command_b[stone, 0].mean().item(),
                          "geometric_support", cmd.loaded()[stone].float().mean().item(),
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
