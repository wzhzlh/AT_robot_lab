"""图纸尺寸、碰撞网格、地图裁剪与雷达张量契约的回归测试，在 Isaac Lab 环境中运行。"""

import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.dog_w1 import (
    stones_layout as layout, stones_observations as obs, stones_terrain as terrain,
)


class DrawingTests(unittest.TestCase):
    def test_collision_and_raster_match_drawing(self):
        meshes, origin = terrain.stones_mesh(1., SimpleNamespace(size=(8., 8.)))
        blocks = np.array([mesh.bounds for mesh in meshes[1:]])
        self.assertEqual(len(blocks), 8)
        np.testing.assert_allclose(blocks[[0, -1], 1] - blocks[[0, -1], 0], [[1.2, 1.2, .2]] * 2)
        np.testing.assert_allclose(blocks[1:-1, 1] - blocks[1:-1, 0], .2)
        self.assertAlmostEqual(blocks[-1, 1, 0] - blocks[0, 0, 0], 4.3)
        for index, gap in [(1, .1), (2, .4)]:
            self.assertAlmostEqual(blocks[index, 0, 0] - blocks[0, 1, 0], gap)
        np.testing.assert_allclose(blocks[3:7, 0, 0] - blocks[1:5, 1, 0], .4)
        self.assertAlmostEqual(blocks[1, 0, 1] - blocks[2, 1, 1], .2)
        centers = blocks.mean(axis=1)
        np.testing.assert_allclose(centers + centers[::-1], np.tile(centers[0] + centers[-1], (8, 1)))
        xy = obs.grid_centers(layout.FULL_SHAPE, layout.FULL_MIN, "cpu").numpy() + origin[:2]
        inside = np.zeros(layout.FULL_SHAPE, dtype=bool)
        for lo, hi in blocks:
            inside |= ((xy > lo[:2]) & (xy < hi[:2])).all(axis=-1)
        np.testing.assert_allclose(obs.StonesMap("cpu").full.numpy(), .2 * inside)

    def test_yaw_crop_centers_and_flat(self):
        m = obs.StonesMap("cpu")
        xy = torch.tensor([layout.STONE_XY[0]] * 3)
        yaw = torch.tensor([0., math.pi / 2, 0.])
        base = torch.tensor([.5, .5, .3])
        flat = torch.tensor([False, False, True])
        centers = m.body_centers(xy, yaw, base, flat)
        torch.testing.assert_close(centers[0, 1], torch.tensor([.3, -.4, -.4]))
        torch.testing.assert_close(centers[1, 1], torch.tensor([-.4, -.3, -.4]))
        self.assertFalse(centers[2].any())
        heights = m.crop(xy, yaw, base, flat).reshape(-1, *layout.LOCAL_SHAPE)
        # 第一桩中心附近和第二桩中心附近均能从裁剪图恢复桩顶高程。
        torch.testing.assert_close(heights[0, 8, 10], torch.tensor(-.3))
        torch.testing.assert_close(heights[0, 14, 2], torch.tensor(-.3))
        torch.testing.assert_close(heights[1, 14, 2], torch.tensor(-.5))
        torch.testing.assert_close(heights[2], torch.full(layout.LOCAL_SHAPE, -.3))

    def test_lidar_missing_cells(self):
        z = torch.zeros(1, 48, 48)
        z[0, 0, :3] = torch.tensor([-.34, float("nan"), float("inf")])
        valid = torch.ones_like(z, dtype=torch.bool)
        valid[0, 0, 3] = False
        packed = layout.lidar_elevation_tensor(z, valid)
        self.assertEqual(packed.shape, (1, 2, 48, 48))
        torch.testing.assert_close(packed[0, :, 0, :5], torch.tensor([[-.34, 0, 0, 0, 0], [1, 0, 0, 0, 1]]))
        with self.assertRaises(ValueError):
            layout.lidar_elevation_tensor(z[:, :32, :20])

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
        torch.testing.assert_close(px[-1], planner.last)
        self.assertAlmostEqual(float(x[-1]), STOP_X, places=5)
        self.assertEqual(float(ratio[-1]), 0.)
        for leg in range(4):
            lane = planner.centers[leg % 2::2]
            self.assertTrue(((planner.targets[leg, :3] - lane).abs() < layout.STONE_SIZE / 2).all())
            self.assertGreater(float(planner.targets[leg, 3, 0]), layout.END_X - layout.PLATFORM_SIZE / 2)
