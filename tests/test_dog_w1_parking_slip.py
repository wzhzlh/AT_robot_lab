"""Wheel tread kinematics and parking brake regression checks."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from test_dog_w1_gait import load_namespace, make_env, torch


TASK = Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1"


class ParkingSlipTest(unittest.TestCase):
    def setUp(self):
        self.ns = load_namespace()
        if not hasattr(torch, "cross"):
            torch.cross = lambda a, b, dim: np.cross(a, b, axis=dim)
        tree = ast.parse((TASK / "actions.py").read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        exec(compile(tree, "actions.py", "exec"), self.ns)

    def close(self, value, expected):
        np.testing.assert_allclose(np.asarray(value), np.asarray(expected), atol=1e-6)

    def test_parking_has_no_upper_spring_torque(self):
        source = (TASK / "actions.py").read_text()
        self.assertNotIn("parking_brake_step", source)
        self.assertNotIn("brake_stiffness", source)
        self.assertNotIn("set_joint_effort_target", source)

    def test_wheel_drive_parks_with_only_a_velocity_target(self):
        tree = ast.parse((TASK / "actions.py").read_text())
        tree.body = [n for n in tree.body if getattr(n, "name", "") == "DogW1WheelVelocityAction"]
        self.ns["JointVelocityAction"] = self.ns["ManagerTermBase"]
        exec(compile(tree, "actions.py", "exec"), self.ns)
        cfg = SimpleNamespace(command_name="base_velocity", translation_threshold=.05, yaw_threshold=.05,
                              stone_max_wheel_speed=None)
        env = make_env()
        drive = self.ns["DogW1WheelVelocityAction"](cfg, env)
        drive._env = env
        drive._env.command[0] = 0.
        drive.cfg = cfg
        drive._joint_ids = [0, 1]
        drive.processed_actions = torch.tensor([[1., -2.], [3., -4.]])
        targets = []
        drive._asset = SimpleNamespace(set_joint_velocity_target=lambda value, joint_ids: targets.append(value))
        drive.apply_actions()
        self.close(targets[0], [[0., 0.], [3., -4.]])

    def test_both_wheel_signs_roll_without_slip_and_spin_is_detected(self):
        # Mirrored left/right spin, identical +X wheel-center translation.
        position = torch.tensor([[[0., .2, .08], [0., -.2, .08]]])
        velocity = torch.tensor([[[.8, 0., 0.], [.8, 0., 0.]]])
        angular = torch.tensor([[[0., 10., 0.], [0., 10., 0.]]])
        func = self.ns["wheel_contact_velocity"]
        self.close(func(position, position, velocity, angular, .08), torch.zeros(1, 2, 3))
        self.close(func(position, position, torch.zeros(1, 2, 3), angular, .08)[..., 0], [[-.8, -.8]])
        self.close(func(position, position, velocity, torch.zeros(1, 2, 3), .08)[..., 0], [[.8, .8]])

        # 同样的轮底滑动，只给正在接地且收到迈步指令的轮子加重惩罚。
        env = make_env()
        robot = env.scene["robot"].data
        robot.body_com_pos_w = robot.body_pos_w
        robot.body_lin_vel_w = torch.zeros(2, 4, 3)
        robot.body_ang_vel_w = torch.zeros(2, 4, 3)
        robot.body_lin_vel_w[:, :, 1] = .2
        env.scene.sensors["contact_forces"].data.current_contact_time[:, 0] = .1
        args = (env, SimpleNamespace(name="contact_forces", body_ids=[0, 1]),
                SimpleNamespace(name="robot", body_ids=[0, 1]), .0765)
        self.close(self.ns["wheel_ground_slip"](*args), [.2, .2])
        self.close(self.ns["wheel_ground_slip"](*args, step_scale=8.), [.2, 1.6])

    def test_com_offset_is_accounted_for(self):
        # COM shifted +1 cm in X, angular Z=2 gives a +Y COM velocity .02.
        center = torch.tensor([[[0., 0., .08]]])
        com = torch.tensor([[[.01, 0., .08]]])
        result = self.ns["wheel_contact_velocity"](
            center, com, torch.tensor([[[0., .02, 0.]]]), torch.tensor([[[0., 0., 2.]]]), .08,
        )
        self.close(result, [[[0., 0., 0.]]])

    def test_stationary_gate_allows_pure_yaw_and_lateral_motion(self):
        env = make_env()
        env.scene["robot"].data.joint_vel = torch.tensor([[2., -2.], [2., -2.]])
        cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
        env.command[:] = 0.
        self.close(self.ns["stationary_wheel_velocity"](env, cfg, "base_velocity"), [4., 4.])
        env.action_manager = SimpleNamespace(action=torch.zeros(2, 16))
        env.action_manager.action[:, -4:] = 2.
        self.close(self.ns["stationary_wheel_velocity"](env, cfg, "base_velocity", action_cost=.25), [5., 5.])
        env.command[0, 2] = .3
        env.command[1, 1] = .3
        self.close(self.ns["stationary_wheel_velocity"](env, cfg, "base_velocity", action_cost=.25), [0., 0.])

    def test_dog_command_preserves_yaw_without_changing_other_tasks(self):
        class Upstream:
            def _resample_command(self, env_ids):
                self.vel_command_b[env_ids] = 0.

            def _update_command(self):
                self.vel_command_b[:] = self.test_command
        class Existing(Upstream):
            def _update_command(self):
                super()._update_command()
                self.vel_command_b[:, 2] = 0.
        tree = ast.parse((TASK / "commands.py").read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        ns = {"UniformVelocityCommand": Upstream, "UniformThresholdVelocityCommand": Existing, "torch": torch}
        ns["moving_command"] = self.ns["moving_command"]
        exec(compile(tree, "commands.py", "exec"), ns)
        command = ns["DogW1VelocityCommand"]()
        command.vel_command_b = torch.zeros(2, 3)
        command.test_command = torch.tensor([[0., 0., .5], [0., 0., 0.]])
        command._update_command()
        self.close(command.vel_command_b, command.test_command)
        if hasattr(torch, "as_tensor"):
            command.device = "cpu"
            command.keyboard = SimpleNamespace(advance=lambda: [0., -.4, 0.])
            command._update_command()
            self.close(command.vel_command_b, [[0., -.4, 0.]] * 2)
            command.keyboard.advance = lambda: [0., 0., 0.]
            command._update_command()
            self.close(command.vel_command_b, torch.zeros(2, 3))

            flat = ns["DogW1FlatVelocityCommand"]()
            limits = SimpleNamespace(lin_vel_x=(-1., 1.), lin_vel_y=(-1., 1.), ang_vel_z=(-1., 1.))
            flat.cfg = SimpleNamespace(sample_flat_axes=True, ranges=limits)
            flat.device = "cpu"
            flat.vel_command_b = torch.zeros(2048, 3)
            flat.vel_command_b[:1024, 0] = .85
            flat.vel_command_b[1024:, 1] = -.85
            flat.is_standing_env = torch.zeros(2048, dtype=torch.bool)
            flat.is_heading_env = torch.ones(2048, dtype=torch.bool)
            flat._env = SimpleNamespace(episode_length_buf=torch.ones(2048))
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(73)
                flat._resample_command(torch.arange(2048))
                self.assertTrue((flat.vel_command_b[:1024, 0] == -.85).any())
                self.assertTrue((flat.vel_command_b[1024:, 1] == .85).any())
                for axis in range(3):
                    speed = flat.vel_command_b[:, axis]
                    self.assertTrue(((speed >= .07) & (speed < .2)).any())
                    self.assertTrue(((speed <= -.07) & (speed > -.2)).any())
                    self.assertTrue((speed.abs() <= 1.).all())
                    self.assertFalse(flat.is_heading_env[speed != 0.].any())
                flat.filtered_error.fill_(1.)
                flat._resample_command([1, 3])
                self.close(flat.filtered_error[:4, 0], [1., 0., 1., 0.])
                flat.vel_command_b.zero_()
                flat._resample_command(torch.arange(2048))
                self.assertTrue((flat.vel_command_b.abs() <= .2).all())
                self.assertGreater(int((flat.vel_command_b[:, 0] < -.07).sum()), 100)


if __name__ == "__main__":
    unittest.main()
