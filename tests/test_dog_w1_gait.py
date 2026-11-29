"""Numerical checks for the dog_w1 wheel support and standing rewards without Isaac Sim.

Uses CPU torch when installed, otherwise a small NumPy tensor adapter for the
operations used here; simulator wiring is checked by check_dog_w1_sim.py.
"""

import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

try:
    import torch
except ImportError:
    class Tensor(np.ndarray):
        def float(self):
            return self.astype(float)

        def clamp(self, min=None, max=None):
            return np.clip(self, min, max).view(Tensor)

        def clamp_min(self, minimum):
            return self.clamp(min=minimum)

        def square(self):
            return self * self

        def abs(self):
            return np.abs(self)

        def sum(self, dim=None, **kwargs):
            return np.asarray(super().sum(axis=kwargs.pop("axis", dim), keepdims=kwargs.pop("keepdim", False), **kwargs)).view(Tensor)

        def mean(self, dim=None, **kwargs):
            return np.asarray(super().mean(axis=dim, **kwargs)).view(Tensor)

        def var(self, dim=None, unbiased=True):
            return np.asarray(np.asarray(self).var(axis=dim, ddof=int(unbiased))).view(Tensor)

        def all(self, dim=None, **kwargs):
            return np.asarray(super().all(axis=dim, **kwargs)).view(Tensor)

        def detach(self):
            return self

        def clone(self):
            return self.copy()

        def expand_as(self, other):
            return np.broadcast_to(self, other.shape).view(Tensor)

    def tensor(value, **kwargs):
        kwargs.pop("device", None)
        return np.array(value, **kwargs).view(Tensor)

    torch = SimpleNamespace(
        Tensor=Tensor, tensor=tensor, pi=math.pi, long=np.int64, bool=bool,
        zeros=lambda *shape, device=None, dtype=None: np.zeros(shape, dtype=dtype).view(Tensor),
        full=lambda shape, value, device=None, dtype=None: np.full(shape, value, dtype=dtype).view(Tensor),
        ones_like=lambda value, dtype=None: np.ones_like(value, dtype=dtype),
        zeros_like=np.zeros_like, maximum=np.maximum, where=lambda condition, a, b: np.where(condition, a, b).view(Tensor), isfinite=np.isfinite,
        stack=lambda values, dim: np.stack(values, axis=dim).view(Tensor), sin=np.sin, cos=np.cos, sigmoid=lambda value: (1.0 / (1.0 + np.exp(-value))),
        linalg=SimpleNamespace(vector_norm=lambda value, dim: np.linalg.norm(value, axis=dim).view(Tensor)),
    )

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1"


class Manager:
    def __init__(self, cfg, env):
        pass


class Scene(dict):
    pass


def load_namespace():
    ns = {"torch": torch, "ManagerTermBase": Manager}
    for name in ("commands.py", "rewards.py"):
        tree = ast.parse((TASK / name).read_text())
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign))]
        exec(compile(tree, name, "exec"), ns)
    return ns


def make_env():
    scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(
        projected_gravity_b=torch.tensor([[0., 0., -1.], [0., 0., -1.]]),
        body_pos_w=torch.zeros(2, 4, 3), root_pos_w=torch.tensor([[0., 0., .35], [0., 0., .35]]),
    )))
    scene.env_origins = torch.zeros(2, 3)
    scene.sensors = {"contact_forces": SimpleNamespace(data=SimpleNamespace(current_contact_time=torch.zeros(2, 4)))}
    command = torch.tensor([[.4, 0., 0.], [0., 0., .4]])
    env = SimpleNamespace(scene=scene, command=command, num_envs=2, device="cpu", step_dt=.02, common_step_counter=0)
    env.command_manager = SimpleNamespace(get_command=lambda _: env.command)
    return env


class DogW1GaitTest(unittest.TestCase):
    def setUp(self):
        self.ns = load_namespace()
        self.env = make_env()
        self.sensor = SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
        self.asset = SimpleNamespace(name="robot", body_ids=[0, 1, 2, 3])

    def assertClose(self, actual, expected):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-6)

    def test_dense_lateral_error_is_independent_of_forward_error(self):
        data = self.env.scene["robot"].data
        data.root_lin_vel_b = torch.tensor([[10., 0., 0.], [0., 0., 0.]])
        self.env.command = torch.tensor([[0., 1., 0.], [0., -1., 0.]])
        error = self.ns["lateral_velocity_error"]
        self.assertClose(error(self.env, "base_velocity", self.asset), [1., 1.])
        data.root_lin_vel_b[:, 1] = torch.tensor([.5, -.5])
        self.assertClose(error(self.env, "base_velocity", self.asset), [.25, .25])
        data.root_lin_vel_b[:, 1] = self.env.command[:, 1]
        self.assertClose(error(self.env, "base_velocity", self.asset), [0., 0.])

    def test_standing_contact_counts_continuous_support_and_turning_is_moving(self):
        contact = self.env.scene.sensors["contact_forces"].data.current_contact_time
        contact[:] = .1
        self.env.command[:] = 0.
        reward = self.ns["standing_contact"]
        for _ in range(3):
            self.assertClose(reward(self.env, "base_velocity", self.sensor), [4., 4.])
            contact[:] += .02
        self.env.command[:, 2] = .1
        self.assertClose(reward(self.env, "base_velocity", self.sensor), [0., 0.])

    def test_standing_recovery_terms_stop_penalizing_after_motion_command(self):
        data = self.env.scene["robot"].data
        data.joint_pos = torch.tensor([[.2]*4, [.2]*4])
        data.default_joint_pos = torch.zeros(2, 4)
        data.joint_vel = torch.tensor([[.5]*4, [.5]*4])
        data.root_lin_vel_b = torch.tensor([[.2, 0., 0.], [.2, 0., 0.]])
        data.root_ang_vel_b = torch.tensor([[0., .3, 0.], [0., .3, 0.]])
        self.asset.joint_ids = [0, 1, 2, 3]
        self.env.command[:] = 0.
        for name, expected in (("standing_posture", .04), ("zero_command_standing_joint", .04),
                               ("standing_joint_velocity", .25),
                               ("standing_base_velocity", .13)):
            self.assertClose(self.ns[name](self.env, "base_velocity", self.asset), [expected]*2)
        self.env.command[:, 2] = .2
        for name in ("standing_posture", "zero_command_standing_joint",
                     "standing_joint_velocity", "standing_base_velocity"):
            self.assertClose(self.ns[name](self.env, "base_velocity", self.asset), [0., 0.])


    def test_flat_contact_rewards_straight_rolling_only(self):
        contact = self.env.scene.sensors["contact_forces"].data.current_contact_time
        contact[:] = .1
        support = self.ns["wheel_support"]
        self.assertClose(support(self.env, "base_velocity", self.sensor, 4, straight_only=True), [1., 0.])
        self.env.command[:] = torch.tensor([[-.4, 0., 0.], [0., .4, 0.]])
        contact[0, :2] = 0.
        self.assertClose(support(self.env, "base_velocity", self.sensor, 4, straight_only=True), [.5, 0.])
        self.assertClose(support(self.env, "base_velocity", self.sensor, 2), [1., 1.])
        self.env.command[:] = 0.
        self.assertClose(support(self.env, "base_velocity", self.sensor, 2), [0., 0.])

    def test_flat_touchdown_reward_only_runs_for_step_commands(self):
        self.ns["feet_air_time"] = lambda *args: torch.tensor([.2, .3])
        air_time = self.ns["stepping_air_time"]
        self.assertClose(air_time(self.env, "base_velocity", .35, self.sensor, .05, .05), [0., .3])
        self.env.command[:] = torch.tensor([[0., -.4, 0.], [0., 0., 0.]])
        self.assertClose(air_time(self.env, "base_velocity", .35, self.sensor, .05, .05), [.2, 0.])

    def test_equal_and_opposite_wheel_speeds_penalized_when_turning(self):
        data = self.env.scene["robot"].data
        data.heading_w = torch.zeros(2)
        data.body_ang_vel_w = torch.tensor([[[0., 10., 0.], [0., -10., 0.]] * 2] * 2)
        reward = self.ns["stepping_wheel_differential"]
        self.assertClose(reward(self.env, "base_velocity", self.asset, .08, .05, .05), [0., .64])
        data.body_ang_vel_w[:, :, 1] = 10.
        self.assertClose(reward(self.env, "base_velocity", self.asset, .08, .05, .05), [0., 0.])


if __name__ == "__main__":
    unittest.main()
