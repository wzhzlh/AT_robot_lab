"""CPU 回归测试。覆盖空帧、姿态、历史地图、双输入学生和 TorchScript。"""

import importlib
from pathlib import Path
import sys
from types import ModuleType
import unittest

import torch

from test_him_policy_consistency import Actor, load

Student = load("stones_student").StonesStudent
package = ModuleType("stones_sensor_test")
package.__path__ = [str(Path(__file__).resolve().parents[1] /
                        "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1")]
sys.modules[package.__name__] = package
sensor = importlib.import_module(package.__name__ + ".stones_lidar")


class StudentTests(unittest.TestCase):
    def test_student_mask_and_export(self):
        torch.manual_seed(5)
        teacher = Actor(num_actor_obs=354, num_one_step_obs=59, num_actions=16, actor_current_frame="last",
                        estimator_vel_slice=(0, 3), estimator_target_slices=((3, 9), (12, 60), (0, 3)),
                        num_critic_obs=2802, terrain_scan_slice=(62, 702),
                        terrain_centers_slice=(2766, 2784), terrain_plan_slice=(2789, 2802),
                        terrain_map_shape=(32, 20), terrain_plan_dim=13)
        net = Student(teacher)
        history = torch.randn(4, 354)
        empty = torch.zeros(4, 2, 32, 20)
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
            net(history, observed.transpose(2, 3))

    def test_sensor_geometry_and_reprojection(self):
        sim = sensor.StonesLidar(2, "cpu", .02, 42)
        self.assertEqual(sim.period, 5)
        self.assertEqual(sensor.POINTS_PER_SCAN, 20_000)
        pos = torch.tensor([[.3, 0., .6065], [.3, 0., .6065]])
        quat = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]])
        yaw = torch.zeros(2)
        first = sim.update(pos, quat, yaw, torch.ones(2))
        # 水平安装时俯角不足以直接看到当前脚下，不能拿理想图补齐。
        self.assertEqual(first.count_nonzero().item(), 0)
        self.assertTrue((sim.stamp == 0).any())
        pos[:, 0] += 1.7
        grid = sim.update(pos, quat, yaw, torch.tensor([False, True]))
        self.assertTrue((grid[0, 1] > 0).any())
        self.assertFalse(grid[1].any())
        sim.tick = sim.ttl + 1
        self.assertFalse(sim.update(pos, quat, yaw, torch.zeros(2)).any())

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
