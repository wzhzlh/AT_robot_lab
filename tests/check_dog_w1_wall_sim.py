"""Isaac Lab smoke check: isaaclab.sh -p tests/check_dog_w1_wall_sim.py --headless."""
import argparse
from pathlib import Path
import sys
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/robot_lab"))
import robot_lab.tasks
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from robot_lab.him import HIMVecEnvWrapper, align_him_critic_observations

try:
    for terrain in ("Wall",):
        task = f"RobotLab-Isaac-Velocity-{terrain}-ATDog-DogW1-v0"
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
        height = cfg.wall_height
        assert cfg.scene.WallFront.spawn.size == (cfg.wall_thickness, cfg.wall_length, height)
        assert cfg.scene.WallFront.init_state.pos == (cfg.wall_x, 0., height / 2)
        assert getattr(cfg.rewards, "phase_swing_clearance", None) is None
        assert cfg.observations.policy.phase is cfg.observations.critic.phase is None
        assert agent.policy.num_one_step_obs == 57
        wrench = cfg.events.randomize_apply_external_force_torque
        assert wrench is not None and wrench.mode == "reset"
        assert wrench.params["force_range"] == (-5.0, 5.0)
        assert wrench.params["torque_range"] == (-5.0, 5.0)
        assert wrench.params["asset_cfg"].body_names == ["base"]
        com = cfg.events.randomize_com_positions
        assert com is not None and com.mode == "startup"
        assert com.params["com_range"] == {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)}
        assert com.params["asset_cfg"].body_names == ["base"]
        assert cfg.events.randomize_push_robot is None
        assert cfg.wall_height_jitter == 0.02
        assert cfg.wall_x_jitter == 0.05
        assert cfg.wall_friction_range == (0.6, 1.0)
        wall_mat = cfg.events.randomize_wall_material
        assert wall_mat is not None and wall_mat.mode == "startup"
        assert wall_mat.params["static_friction_range"] == (0.6, 1.0)
        assert wall_mat.params["dynamic_friction_range"] == (0.6, 1.0)
        assert wall_mat.params["restitution_range"] == (0.0, 0.0)
        assert wall_mat.params["asset_cfg"].name == "WallFront"
        assert cfg.terminations.illegal_contact is None
        assert cfg.rewards.wall_response_lift.weight > 0
        assert cfg.rewards.feet_contact.params["wall_contact_gait"]
        assert cfg.scene.wall_contact_base.filter_prim_paths_expr == ["{ENV_REGEX_NS}/WallFront"]
        cfg.from_dict(cfg.to_dict())
        cfg.seed = 42
        cfg.scene.num_envs = 20
        cfg.commands.base_velocity.debug_vis = False
        cfg.episode_length_s = 0.2
        cfg.sim.device = args.device
        cfg.observations.policy.history_length = 6
        cfg.observations.policy.flatten_history_dim = True
        align_him_critic_observations(cfg, agent)
        env = HIMVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=100., num_one_step_obs=agent.policy.num_one_step_obs,
                              history_order=agent.policy.history_order,
                              estimator_target_term_names=agent.policy.estimator_target_term_names)
        try:
            assert (env.num_obs, env.num_privileged_obs, env.num_actions) == (342, 72, 16)
            env.reset()
            logged_wall_rates = set()
            seen = set()
            for _ in range(50):
                _, rewards, _, extras = env.step(torch.zeros(20, 16, device=env.device))
                assert torch.isfinite(rewards).all()
                command = env.unwrapped.command_manager.get_term("base_velocity")
                wall = command.wall_episode
                assert wall.sum() == 13
                local_z = env.unwrapped.scene["WallFront"].data.root_pos_w[:, 2] - env.unwrapped.scene.env_origins[:, 2]
                assert torch.allclose(local_z[wall], height / 2 + command.wall_offset[wall, 1], atol=1e-5)
                assert (local_z[~wall] < -height / 2).all()
                for name, mask in (("wall", wall), ("lateral", command.command[:, 1] != 0),
                                   ("turn", ~wall & (command.command[:, 2] != 0)),
                                   ("roll", ~wall & (command.command[:, 0] > 0)),
                                   ("idle", command.is_standing_env)):
                    if mask.any():
                        seen.add(name)
                assert (command.command[command.is_standing_env] == 0).all()
                assert not ((command.command[~wall, 0] != 0) & (command.command[~wall, 1] != 0)).any()
                logged_wall_rates.update(k for k in extras.get("log", {}) if k.startswith("Metrics/wall/"))
                state = env.unwrapped.reward_manager.get_term_cfg("wall_response_hip").func
                assert torch.isfinite(state.values["slip"]).all()
                assert env.unwrapped.scene.sensors["wall_contact_base"].data.force_matrix_w is not None
            assert seen == {"wall", "lateral", "turn", "roll", "idle"}, seen
            assert len(logged_wall_rates) == 7, logged_wall_rates
            assert agent.to_dict()["training_start_min_std"] is None
            print("WALL_OK", terrain, flush=True)
        finally:
            env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
