"""Run with isaaclab.sh -p tests/check_dog_w1_sim.py --headless.

Checks all five config/runner pairs, then steps four flat environments and checks
HIM estimator supervision and inference/export agreement. Does not train a policy.
"""

import argparse
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/robot_lab"))
import robot_lab.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from robot_lab.him import HIMOnPolicyRunner, HIMVecEnvWrapper, align_him_critic_observations
from robot_lab.him.exporter import export_him_policy_as_jit, export_him_deployment_metadata


def main():
    expected_names = ["phase", "base_ang_vel", "projected_gravity", "velocity_commands",
                      "joint_pos", "joint_vel", "actions"]
    for terrain in ("Flat", "Rough", "Slope", "Sand", "Stairs"):
        task = f"RobotLab-Isaac-Velocity-{terrain}-ATDog-DogW1-v0"
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
        cfg.from_dict(cfg.to_dict())
        align_him_critic_observations(cfg, agent)
        names = [name for name, value in vars(cfg.observations.policy).items() if hasattr(value, "func")]
        assert names == (expected_names[1:] if terrain == "Flat" else expected_names), (terrain, names)
        assert cfg.base_link_name == "base"
        wrench = cfg.events.randomize_apply_external_force_torque
        assert wrench.mode == "reset"
        assert wrench.params["asset_cfg"].body_names == ["base"]
        wrench_range = (-5.0, 5.0) if terrain == "Flat" else (-10.0, 10.0)
        assert wrench.params["force_range"] == wrench_range
        assert wrench.params["torque_range"] == wrench_range
        assert len(cfg.actions.joint_pos.joint_names) == 12
        assert len(cfg.actions.joint_vel.joint_names) == 4
        assert cfg.rewards.feet_contact_without_cmd.func.__name__ == "standing_contact"
        assert cfg.rewards.feet_air_time is None
        if terrain == "Flat":
            assert cfg.actions.joint_vel.class_type.__name__ == "DogW1WheelVelocityAction"
            assert cfg.commands.base_velocity.class_type.__name__ == "DogW1FlatVelocityCommand"
            assert cfg.commands.base_velocity.resampling_time_range == (2.5, 5.)
            assert cfg.rewards.feet_slide.params["step_scale"] > 1.
            assert cfg.rewards.wheel_vel_zero_cmd_l2.params["action_cost"] > 0.
            assert cfg.rewards.feet_slide.func.__name__ == "wheel_ground_slip"
            assert cfg.rewards.wheel_vel_zero_cmd_l2.func.__name__ == "stationary_wheel_velocity"
            assert cfg.rewards.feet_contact.func.__name__ == "wheel_step_contact"
            assert cfg.observations.critic.phase is None
            assert cfg.rewards.lateral_velocity_error.weight < 0
            assert cfg.terminations.illegal_contact is not None
            assert cfg.terminations.bad_orientation.params["limit_angle"] == 1.0
            assert cfg.events.randomize_push_robot.params["velocity_range"]["y"] == (-0.2, 0.2)
            assert cfg.rewards.feet_distance_y_exp.params["asset_cfg"].preserve_order
            assert cfg.rewards.standing_base_velocity.weight == -10.0
            assert agent.algorithm.entropy_coef == 0.003
        else:
            assert cfg.rewards.feet_contact.func.__name__ == "PhaseContactReward"
            assert cfg.rewards.phase_swing_clearance.weight < 0
            for name, value in cfg.observations.policy.phase.params.items():
                assert cfg.rewards.feet_contact.params[name] == value
                assert cfg.rewards.phase_swing_clearance.params[name] == value
            assert cfg.observations.critic.phase is not None
        assert not cfg.observations.critic.enable_corruption
        for entry in ("rsl_rl_cfg_entry_point", "cusrl_cfg_entry_point"):
            load_cfg_from_registry(task, entry)
        print("CONFIG_OK", terrain)

    task = "RobotLab-Isaac-Velocity-Flat-ATDog-DogW1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
    cfg.scene.num_envs = 4
    cfg.sim.device = args.device
    if args.headless:
        cfg.commands.base_velocity.debug_vis = False
    cfg.observations.policy.history_length = agent.policy.history_length
    cfg.observations.policy.flatten_history_dim = True
    align_him_critic_observations(cfg, agent)
    raw_env = gym.make(task, cfg=cfg)
    env = HIMVecEnvWrapper(
        raw_env, clip_actions=100.0, num_one_step_obs=agent.policy.num_one_step_obs,
        history_order=agent.policy.history_order,
        estimator_target_term_names=agent.policy.estimator_target_term_names,
    )
    try:
        runner = HIMOnPolicyRunner(env, agent.to_dict(), device=args.device)
        model = runner.alg.actor_critic
        assert (env.num_obs, env.num_one_step_obs, env.num_privileged_obs, env.num_actions) == (342, 57, 60, 16)
        assert sum(stop - start for start, stop in model.target_slices) == 57
        command = env.unwrapped.command_manager.get_term("base_velocity")
        wheels = env.unwrapped.action_manager.get_term("joint_vel")
        command_slice = env.policy_one_step_term_slices["velocity_commands"]
        for key in ([0., -.1, 0.], [0., 0., .1], [0., 0., 0.]):
            command.keyboard = SimpleNamespace(advance=lambda key=key: key)
            obs, _, _, _ = env.step(torch.ones(4, 16, device=env.device))
            expected = torch.tensor(key, device=env.device).expand(4, -1)
            torch.testing.assert_close(command.vel_command_b, expected)
            torch.testing.assert_close(obs[:, -57:][:, command_slice], expected)
            torch.testing.assert_close(wheels.velocity_target(), wheels.processed_actions * float(any(key)))
        command.keyboard = None
        for _ in range(10):
            obs = env.get_observations()
            with torch.inference_mode():
                actions = model.act_inference(obs)
            _, rewards, _, _ = env.step(actions)
            assert torch.isfinite(rewards).all()
            assert torch.isfinite(env.get_critic_observations()).all()
        obs = env.get_observations()
        teacher, valid = env.get_estimator_next_critic_observations()
        losses = model.estimator.update(obs, teacher, valid_mask=valid)
        assert all(torch.isfinite(torch.tensor(value)) for value in losses)
        with tempfile.TemporaryDirectory() as output:
            export_him_policy_as_jit(model, output)
            export_him_deployment_metadata(model, env, output)
            scripted = torch.jit.load(str(Path(output) / "policy.pt"), map_location=env.device)
            with torch.inference_mode():
                torch.testing.assert_close(scripted(obs), model.act_inference(obs))
        print("HIM_OK: actor history=342, critic=60, actions=16, teacher=57")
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
