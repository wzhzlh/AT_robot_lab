"""图纸尺寸、碰撞网格、静态地图与无测力支撑判定的回归测试，在 Isaac Lab 环境中运行。"""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1 import (
    stones_layout as layout, stones_observations as obs, stones_terrain as terrain,
)


class DrawingTests(unittest.TestCase):
    def test_him_proprioception_and_map_inputs(self):
        from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

        for terrain in ("Flat", "Wall", "Stones", "StonesResidual", "Gap"):
            task = f"RobotLab-Isaac-Velocity-{terrain}-ATDog-DogW1-v0"
            cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
            agent = load_cfg_from_registry(task, "rsl_rl_him_cfg_entry_point")
            mapped = terrain in ("Stones", "StonesResidual", "Gap")
            self.assertEqual(cfg.use_terrain_map, mapped)
            self.assertEqual(agent.policy.num_one_step_obs, 59 if mapped else 57)
            self.assertEqual(agent.policy.history_length, 6)
            self.assertEqual(cfg.observations.policy.phase is not None, mapped)
            self.assertEqual(cfg.observations.critic.phase is not None, mapped)
            self.assertEqual(getattr(agent.policy, "terrain_scan_term_name", None), "map_pose" if mapped else None)
            for key in ("map_pose", "single_target"):
                self.assertEqual(getattr(cfg.observations.critic, key, None) is not None, mapped)
            if not mapped:
                names = tuple(k for k, v in vars(cfg.observations.policy).items() if hasattr(v, "func"))
                self.assertEqual(names, tuple(agent.policy_terms))
                self.assertEqual(cfg.rewards.feet_contact.func.__name__, "wheel_step_contact")

    def test_force_free_config_is_local_to_fixed_stones(self):
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.flat_env_cfg import (
            ATDogDogW1FlatEnvCfg,
        )
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_residual import (
            ResidualStonesEnvCfg,
        )

        fixed = ResidualStonesEnvCfg()
        self.assertIsNone(fixed.scene.contact_forces)
        self.assertFalse(fixed.scene.robot.spawn.activate_contact_sensors)
        self.assertIsNone(fixed.terminations.illegal_contact)
        for term in (fixed.rewards.feet_contact, fixed.rewards.feet_contact_without_cmd, fixed.rewards.feet_slide):
            self.assertIsNone(term.params["sensor_cfg"])
        flat = ATDogDogW1FlatEnvCfg()
        # 纯平地最终配置关闭轮速方差项，区别于共享的初始奖励配置。
        self.assertIsNone(flat.rewards.wheel_vel_variance)
        self.assertTrue(flat.scene.robot.spawn.activate_contact_sensors)
        self.assertIsNotNone(flat.scene.contact_forces)
        self.assertEqual(flat.rewards.feet_contact.params["sensor_cfg"].name, "contact_forces")

    def test_support_without_contact_sensor(self):
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_fixed import (
            FixedStonesCommand, FixedStonesEnvCfg,
        )

        origins = torch.tensor([[3., -2., .5], [-3., 1., .2]])
        feet = torch.tensor([[[.05, 0., .278], [.15, 0., .2765], [0., 0., .29], [0., 0., .2765]],
                             [[.6, 0., .0765], [0., 0., .2765], [0., 0., .0765], [0., 0., .075]]])
        quat = torch.tensor([.5**.5, .5**.5, 0., 0.]).repeat(2, 4, 1)
        data = SimpleNamespace(body_pos_w=feet + origins[:, None], body_link_lin_vel_w=torch.zeros_like(feet),
                               body_quat_w=quat)
        data.body_link_lin_vel_w[0, 3, 2] = -.2
        data.body_link_lin_vel_w[1, 2, 2] = .2
        # 第二个盒子已经沉到地面以下，不能支撑位于空隙中的轮子。
        box = torch.tensor([[[0., 0., .2, 0., .2], [.15, 0., .2, -2., -1.8]]]).expand(2, -1, -1)
        env = SimpleNamespace(scene=SimpleNamespace(env_origins=origins), cfg=FixedStonesEnvCfg())
        vertices = torch.tensor([[0., -.07876, 0.], [0., -.0762, .013], [.070, 0., 0.]])
        cmd = SimpleNamespace(robot=SimpleNamespace(data=data), feet=[0, 1, 2, 3], _env=env,
                              wheel_hulls=vertices.repeat(4, 1, 1), world_up=torch.tensor([0., 0., 1.]),
                              flat=torch.tensor([False, True]), box=box)
        self.assertEqual(FixedStonesCommand.loaded(cmd).tolist(),
                         [[True, False, False, False], [True, False, False, True]])
        # 相同轮轴方向下，轮子转动四分之一圈会改变多面体的最低点。
        quat[0, 0] = torch.tensor([.5, .5, -.5, .5])
        self.assertFalse(FixedStonesCommand.loaded(cmd)[0, 0])
        quat[0, 0] = quat[0, 1]
        # 轮轴竖直分量为 -0.6 时，较低的胎肩在轮轴下方约 68.8 mm。
        data.body_pos_w[0, 0, 2] = origins[0, 2] + .2688
        self.assertFalse(FixedStonesCommand.loaded(cmd)[0, 0])
        quat[0, 0] = torch.tensor([.2**.5, .8**.5, 0., 0.])
        self.assertTrue(FixedStonesCommand.loaded(cmd)[0, 0])

    def test_collision_and_raster_match_drawing(self):
        meshes, origin = terrain.stones_mesh(1., SimpleNamespace(size=(8., 8.)))
        blocks = np.array([mesh.bounds for mesh in meshes[1:]])
        self.assertEqual(len(blocks), 8)
        np.testing.assert_allclose(blocks[[0, -1], 1] - blocks[[0, -1], 0], [[.8, .8, .2]] * 2)
        np.testing.assert_allclose(blocks[1:-1, 1] - blocks[1:-1, 0], .2)
        self.assertAlmostEqual(blocks[-1, 1, 0] - blocks[0, 0, 0], 3.5)
        for index, gap in [(1, .1), (2, .4)]:
            self.assertAlmostEqual(blocks[index, 0, 0] - blocks[0, 1, 0], gap)
        np.testing.assert_allclose(blocks[3:7, 0, 0] - blocks[1:5, 1, 0], .4)
        self.assertAlmostEqual(blocks[1, 0, 1] - blocks[2, 1, 1], .2)
        centers = blocks.mean(axis=1)
        np.testing.assert_allclose(centers + centers[::-1], np.tile(centers[0] + centers[-1], (8, 1)))
        np.testing.assert_allclose((centers - origin)[[0, -1], 0], [.2, 2.9])
        self.assertEqual(layout.FULL_SHAPE, (86, 24))
        xy = obs.grid_centers(layout.FULL_SHAPE, layout.FULL_MIN, "cpu").numpy() + origin[:2]
        inside = np.zeros(layout.FULL_SHAPE, dtype=bool)
        for lo, hi in blocks:
            inside |= ((xy > lo[:2]) & (xy < hi[:2])).all(axis=-1)
        np.testing.assert_allclose(obs.StonesMap("cpu").full.numpy(), .2 * inside)

    def test_planner_roll_swing_and_stop(self):
        from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1.stones_planner import (
            STOP_X, StonesPlanner, braking_profile,
        )
        planner = StonesPlanner("cpu")
        x, ratio = braking_profile(torch.linspace(.27, 3.55, 3281))
        px, lift, index = planner.path(x)
        self.assertTrue(torch.isfinite(px).all())
        self.assertLessEqual(int((lift > 0).sum(1).max()), 1)
        self.assertTrue((lift[index == 4] == 0).all())
        self.assertLess(float(px.diff(dim=0).abs().max()), .007)
        self.assertGreaterEqual(float(px.diff(dim=0).min()), -1.e-6)
        # 后轮在桩顶保持向前滚动，中点相对线性插值延后 3.5 cm。
        for leg in (2, 3):
            mid = (planner.knots[leg, :-1, 1] + planner.knots[leg, 1:, 0]) / 2
            linear = (planner.knots[leg, :-1, 3] + planner.knots[leg, 1:, 2]) / 2
            torch.testing.assert_close(planner.path(mid)[0][:, leg], linear - .035)
        # 右后轮最后登台时，两前轮都在平台上支撑。
        front_x, front_lift, _ = planner.path(torch.tensor([2.71, 2.78, 2.84]))
        self.assertFalse(front_lift[:, :2].any())
        self.assertTrue((front_x[:, :2] > layout.END_X - layout.PLATFORM_SIZE / 2).all())
        self.assertTrue((index[-1] == 4).all())
        self.assertTrue(((px[-1] - layout.END_X).abs() < layout.PLATFORM_SIZE / 2 - .03).all())
        self.assertTrue(((planner.first - layout.START_X).abs() < layout.PLATFORM_SIZE / 2).all())
        torch.testing.assert_close(px[-1], planner.last)
        self.assertAlmostEqual(float(x[-1]), STOP_X, places=5)
        self.assertEqual(float(ratio[-1]), 0.)
        for leg in range(4):
            lane = planner.centers[leg % 2::2]
            self.assertTrue(((planner.targets[leg, :3] - lane).abs() < layout.STONE_SIZE / 2).all())
            self.assertGreater(float(planner.targets[leg, 3, 0]), layout.END_X - layout.PLATFORM_SIZE / 2)
