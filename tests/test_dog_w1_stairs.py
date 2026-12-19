"""不启动 Isaac Sim，检查上阶指令与课程边界。"""

import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab"
TASK = ROOT / "tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1"


class BaseCommand:
    def _update_command(self):
        pass

    def _resample_command(self, ids):
        self.vel_command_b[ids] = 0.0
        self.vel_command_b[ids, 0] = -0.6


def load_terms():
    scope = dict(torch=torch, StairsVelocityCommand=BaseCommand)
    for path, names in [
        (ROOT / "gait.py", {"stair_traversal_success"}),
        (TASK / "stairs_motion.py", {"WheelStairsCommand", "wheel_stairs_levels"}),
    ]:
        nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope["WheelStairsCommand"], scope["wheel_stairs_levels"]


Command, levels = load_terms()


class StairsTest(unittest.TestCase):
    def setUp(self):
        n = 20
        cmd = self.cmd = Command.__new__(Command)
        cmd.device = "cpu"
        origins = torch.zeros(n, 3)
        origins[:13, 2] = -0.91
        origins[:, 0] = 10.0
        cmd._env = NS(scene=NS(env_origins=origins))
        cmd.vel_command_b = torch.zeros_like(origins)
        cmd._travel_direction = torch.zeros(n, 2)
        cmd.is_standing_env = torch.zeros(n, dtype=torch.bool)
        cmd.on_top = torch.zeros_like(cmd.is_standing_env)
        cmd.wheel_ids = [0, 1, 2, 3]
        cmd.robot = NS(data=NS(body_pos_w=torch.zeros(n, 4, 3)))
        cmd._resample_command(torch.arange(n))

    def test_mixed_and_partial_reset(self):
        cmd = self.cmd
        self.assertEqual(int(cmd._env._stair_flat_mask.sum()), 7)
        self.assertTrue((cmd.vel_command_b[:13, 0] > 0.5).all())
        before = cmd.vel_command_b.clone()
        cmd._resample_command([0, 17])
        self.assertTrue(torch.equal(before[1:17], cmd.vel_command_b[1:17]))
        self.assertTrue(((cmd.vel_command_b != 0).sum(1) <= 1).all())

    def test_wait_for_last_wheel_and_ignore_flat(self):
        cmd = self.cmd
        cmd.robot.data.body_pos_w[:, :, 0] = 13.2
        cmd.robot.data.body_pos_w[0, 3, 0] = 12.99
        cmd.vel_command_b[-1, 0] = 0.4
        cmd._update_command()
        self.assertGreater(float(cmd.vel_command_b[0, 0]), 0.0)
        self.assertTrue(cmd.on_top[1:13].all())
        self.assertFalse(cmd.on_top[13:].any())
        self.assertAlmostEqual(float(cmd.vel_command_b[-1, 0]), 0.4)
        cmd.robot.data.body_pos_w[0, 3, 0] = 13.12
        cmd._update_command()
        self.assertEqual(float(cmd.vel_command_b[0, 0]), 0.0)

    def test_progress_alone_does_not_promote(self):
        cmd = self.cmd
        env = cmd._env
        cmd._had_translation = cmd._start_valid = ~env._stair_flat_mask
        cmd.metrics = dict(stair_progress=torch.full((20,), 3.4), stair_height_change=torch.full((20,), 0.5))
        cmd.cfg = NS(success_distance=3.25, min_height_change=0.2)
        cmd.streak = torch.full((20,), 2)
        cmd.on_top[1] = True
        env.command_manager = NS(get_term=lambda name: cmd)
        env.termination_manager = NS(terminated=torch.zeros(20, dtype=torch.bool))
        moved = []
        env.scene.terrain = NS(
            terrain_levels=torch.zeros(20, dtype=torch.long),
            max_terrain_level=8,
            update_env_origins=lambda ids, up, down: moved.append(ids[up].tolist()),
        )
        levels(env, torch.arange(20))
        self.assertEqual(moved, [[1]])


if __name__ == "__main__":
    unittest.main()
