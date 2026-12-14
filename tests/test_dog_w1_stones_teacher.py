"""在 CPU 上验证热启动的动作等价性，以及地形分支在更新后能收到梯度。"""

import unittest
import copy

import torch

from test_him_policy_consistency import Actor, Runner, load


class TerrainTeacherTests(unittest.TestCase):
    def test_stones_action_config_keeps_support_residual_and_wheel_roll_residual(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        cfg = (root / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1/stones_env_cfg.py").read_text()
        actions = (root / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1/actions.py").read_text()
        self.assertIn("planner_support_action_scale = 0.10", cfg)
        self.assertIn("stone_wheel_residual_scale", actions)
        self.assertIn("stone_target = feedforward + residual", actions)
        self.assertIn('self.wheel_joint_names = ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"]', cfg)

    def test_success_is_terminal_and_excluded_from_flat_group(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        cfg = (root / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1/stones_env_cfg.py").read_text()
        goals = (root / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1/stones_goals.py").read_text()
        self.assertIn("DoneTerm(func=stones_goal_reached, time_out=False)", cfg)
        self.assertIn("valid &= ~cmd.flat", goals)

    def test_checkpoint_migration_preserves_stone_centers_and_adds_plan_inputs(self):
        cfg = dict(num_actor_obs=354, num_one_step_obs=59, num_actions=16, actor_current_frame="last",
                   estimator_vel_slice=(0, 3), estimator_target_slices=((3, 9), (12, 60), (0, 3)))
        model = Actor(**cfg, num_critic_obs=1858, terrain_scan_slice=(62, 702),
                      terrain_centers_slice=(702, 720), terrain_plan_slice=(720, 733),
                      terrain_map_shape=(32, 20), terrain_plan_dim=13)
        old_state = copy.deepcopy(model.state_dict())
        old_state["critic.0.weight"] = old_state["critic.0.weight"][:, :-1]
        old_terrain = torch.randn(128, 32 * 20 + 18 + 12)
        old_state["terrain_encoder.0.weight"] = old_terrain
        old_terms = [{"name": "base", "dim": 62}, {"name": "map", "dim": 640},
                     {"name": "centers", "dim": 18}, {"name": "foot_plan", "dim": 12},
                     {"name": "tail", "dim": 1125}]
        new_terms = [{"name": "base", "dim": 62}, {"name": "map", "dim": 640},
                     {"name": "centers", "dim": 18}, {"name": "foot_plan", "dim": 13},
                     {"name": "tail", "dim": 1125}]
        runner = Runner.__new__(Runner)
        runner.alg = type("Algorithm", (), {"actor_critic": model})()
        migrated = runner._migrate_critic_input_weights(old_state,
                                                         {"groups": {"critic": old_terms}},
                                                         {"groups": {"critic": new_terms}})
        torch.testing.assert_close(migrated["terrain_encoder.0.weight"][:, 640:658], old_terrain[:, 640:658])
        torch.testing.assert_close(migrated["terrain_encoder.0.weight"][:, 658:670], old_terrain[:, 658:670])
        self.assertEqual(torch.count_nonzero(migrated["terrain_encoder.0.weight"][:, 670:671]).item(), 0)
        self.assertEqual(torch.count_nonzero(migrated["critic.0.weight"][:, 720:733]).item(), 0)

    def test_warm_start_and_scan_gradient(self):
        torch.manual_seed(21)
        cfg = dict(num_actor_obs=354, num_one_step_obs=59, num_actions=16, actor_current_frame="last",
                   estimator_vel_slice=(0, 3), estimator_target_slices=((3, 9), (12, 60), (0, 3)))
        blind = Actor(**cfg, num_critic_obs=62)
        model = Actor(**cfg, num_critic_obs=1858, terrain_scan_slice=(62, 702),
                      terrain_centers_slice=(702, 720), terrain_plan_slice=(720, 733),
                      terrain_map_shape=(32, 20), terrain_plan_dim=13)
        state = Runner._expand_blind_actor(model, blind.state_dict())
        state["critic.0.weight"] = torch.nn.functional.pad(state["critic.0.weight"], (0, 1796))
        model.load_state_dict(state)
        history, critic = torch.randn(8, 354), torch.randn(8, 1858)
        expected = blind.act_inference(history).detach()
        torch.testing.assert_close(model.act_inference(history, critic), expected)
        torch.testing.assert_close(model.evaluate(critic), blind.evaluate(critic[:, :62]))
        optimizer = torch.optim.Adam(model.policy_parameters(), lr=0.001)
        for _ in range(2):
            optimizer.zero_grad()
            model.act(history, critic_observations=critic)
            model.action_mean.square().mean().backward()
            optimizer.step()
        self.assertGreater(model.terrain_encoder[0].weight.grad.norm().item(), 0)
        output = model.act_inference(history, critic)
        self.assertFalse(torch.equal(model.act_inference(history, critic.flip(0)), output))
        changed_plan = critic.clone()
        changed_plan[:, 720:733] += 0.25
        self.assertFalse(torch.equal(output, model.act_inference(history, changed_plan)))
        # 修改 critic 真值线速度等特权项，策略动作必须一致。
        other = critic.clone()
        other[:, :62] = torch.randn_like(other[:, :62])
        other[:, 733:] = torch.randn_like(other[:, 733:])
        torch.testing.assert_close(output, model.act_inference(history, other), atol=0, rtol=0)
        exporter = load("exporter")._HIMTerrainExporter(model)
        torch.testing.assert_close(output, torch.jit.script(exporter)(
            history, critic[:, 62:702].reshape(-1, 32, 20),
            critic[:, 702:720].reshape(-1, 6, 3), critic[:, 720:733],
        ))


if __name__ == "__main__":
    unittest.main()
