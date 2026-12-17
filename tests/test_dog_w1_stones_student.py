"""CPU 回归测试。覆盖空帧、姿态、历史地图、双输入学生和 TorchScript。"""

import importlib
from pathlib import Path
import sys
from types import ModuleType
import unittest
import xml.etree.ElementTree as ET

import torch

from test_him_policy_consistency import Actor, load

Student = load("stones_student").StonesStudent
package = ModuleType("stones_sensor_test")
package.__path__ = [str(Path(__file__).resolve().parents[1] /
                        "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1")]
sys.modules[package.__name__] = package
sensor = importlib.import_module(package.__name__ + ".stones_lidar")


class StudentTests(unittest.TestCase):
    def test_mount_matches_urdf_and_student_contract(self):
        layout = importlib.import_module(package.__name__ + ".stones_layout")
        urdf = Path(__file__).resolve().parents[1] / "source/robot_lab/data/Robots/atdog/dog_w1/urdf/dog_w1.urdf"
        joint = ET.parse(urdf).find("joint[@name='base_to_mid360']")
        self.assertEqual(joint.get("type"), "fixed")
        origin = joint.find("origin")
        self.assertEqual(tuple(map(float, origin.get("xyz").split())), layout.LIDAR_XYZ)
        self.assertEqual(tuple(map(float, origin.get("rpy").split())), (torch.pi, 0., 0.))
        for grid in (layout.lidar_contract(), layout.gap_lidar_contract()):
            self.assertEqual(grid["student_tensor"]["shape"], ["batch", 2, 48, 48])
            self.assertEqual(grid["mount_rpy_deg"], [180., 0., 0.])
            self.assertEqual(grid["local_min_xy_m"], [-1.2, -1.2])
        self.assertEqual(layout.elevation_contract()["local_shape_xy"], [32, 20])

    def test_student_mask_and_export(self):
        torch.manual_seed(5)
        teacher = Actor(num_actor_obs=354, num_one_step_obs=59, num_actions=16, actor_current_frame="last",
                        estimator_vel_slice=(0, 3), estimator_target_slices=((3, 9), (12, 60), (0, 3)),
                        num_critic_obs=2802, terrain_scan_slice=(62, 702),
                        terrain_centers_slice=(2766, 2784), terrain_plan_slice=(2789, 2802),
                        terrain_map_shape=(32, 20), terrain_plan_dim=13)
        net = Student(teacher)
        history = torch.randn(4, 354)
        empty = torch.zeros(4, 2, 48, 48)
        unknown = empty.clone()
        unknown[:, 0] = torch.nan
        torch.testing.assert_close(net(history, empty), net(history, unknown))
        observed = torch.ones_like(empty)
        observed[:, 0] = -.25
        output = net(history, observed)
        self.assertEqual(output.shape, (4, 16))
        self.assertFalse(torch.equal(output, net(history, empty)))
        torch.testing.assert_close(output, torch.jit.script(net)(history, observed))
        output.square().mean().backward()
        self.assertGreater(net.grid[0].weight.grad.abs().sum().item(), 0.)
        self.assertTrue(all(p.grad is None for p in net.actor.parameters()))
        with self.assertRaises(ValueError):
            net(history, observed[:, :, :32, :20])

    def test_sensor_geometry_and_reprojection(self):
        sim = sensor.StonesLidar(2, "cpu", .02, 42)
        self.assertEqual(sim.period, 5)
        self.assertEqual(sensor.POINTS_PER_SCAN, 20_000)
        pos = torch.tensor([[.3, 0., .6065], [.3, 0., .6065]])
        quat = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]])
        yaw = torch.zeros(2)
        first = sim.update(pos, quat, yaw, torch.ones(2))
        self.assertEqual(first.shape, (2, 2, 48, 48))
        self.assertEqual(sim.ttl, 200)
        for quadrant in first[0, 1].unfold(0, 24, 24).unfold(1, 24, 24).flatten(0, 1):
            self.assertTrue(quadrant.any())
        # 正下方仍有近场盲区。
        self.assertFalse(first[:, 1, 23:25, 23:25].any())
        self.assertTrue((sim.stamp == 0).any())
        pos[:, 0] += 1.7
        grid = sim.update(pos, quat, yaw, torch.tensor([False, True]))
        self.assertTrue((grid[0, 1] > 0).any())
        self.assertFalse(grid[1].any())
        sim.tick = sim.ttl + 1
        self.assertFalse(sim.update(pos, quat, yaw, torch.zeros(2)).any())

    def test_mount_and_grid_axes(self):
        sim = sensor.StonesLidar(1, "cpu", .02, 42)
        base = torch.zeros(1, 3)
        q = 2 ** -.5
        for quat, expected in [
            ([1., 0., 0., 0.], [.15, 0., .20]),
            ([q, 0., 0., q], [0., .15, .20]),
            ([q, 0., q, 0.], [.20, 0., -.15]),
            ([q, q, 0., 0.], [.15, -.20, 0.]),
        ]:
            pos, _ = sim._pose(base, torch.tensor([quat]))
            torch.testing.assert_close(pos, torch.tensor([expected]))
        # 航向旋转 90° 后，前方对应世界 +Y，右侧对应世界 +X。
        sim.tick = 1
        key = sim._key(torch.tensor([.125]), torch.tensor([.375]))
        sim.stamp[0, key] = 0
        sim.z[0, key] = -.3
        grid = sim.update(base, torch.tensor([[q, 0., 0., q]]), torch.tensor([torch.pi/2]), torch.zeros(1))
        self.assertEqual(grid[0, 1].sum(), 1)
        torch.testing.assert_close(grid[0, :, 28, 26], torch.tensor([-.5, 1.]))
        self.assertAlmostEqual(sim.x.min().item(), -1.175, places=6)
        self.assertAlmostEqual(sim.y.max().item(), 1.175, places=6)

    def test_pitch_changes_visibility_and_seed_is_repeatable(self):
        pos = torch.tensor([[.3, 0., .6065]])
        pitch = torch.tensor(.8)
        quat = torch.tensor([[(pitch/2).cos(), 0., (pitch/2).sin(), 0.]])
        def scan():
            sim = sensor.StonesLidar(1, "cpu", .02, 13)
            return sim.update(pos, quat, torch.zeros(1), torch.ones(1))
        grid = scan()
        torch.testing.assert_close(grid, scan())
        self.assertTrue(grid[:, 1].any())
        self.assertTrue(torch.isfinite(grid).all())
        self.assertTrue((grid[:, 0][grid[:, 1] == 0] == 0).all())
