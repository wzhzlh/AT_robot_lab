"""用合成接触记录验证整段评估。没有踩齐六桩、触底或超时均不能计入通过。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/reinforcement_learning/rsl_rl"))
from stones_benchmark import benchmark, focus_step


class FakeEnv:
    num_envs = 20
    max_episode_length = 16
    device = "cpu"
    seed = staticmethod(torch.manual_seed)

    def __init__(self):
        self.unwrapped = self
        data = SimpleNamespace(body_pos_w=torch.zeros(20, 4, 3), root_pos_w=torch.zeros(20, 3))
        self.scene = SimpleNamespace(env_origins=torch.zeros(20, 3))
        self.cmd = SimpleNamespace(target=torch.zeros(20, 8), flat=torch.arange(20) >= 13, recent=torch.zeros(3), group_level=torch.zeros(20),
                                   robot=SimpleNamespace(data=data), feet=[0, 1, 2, 3],
                                   box=torch.zeros(20, 16, 5), speed=torch.zeros(20),
                                   loaded=lambda: torch.ones(20, 4, dtype=torch.bool),
                                   level=0, windows=1,
                                   bottom=torch.arange(20) == 1, ended=torch.arange(20) == 1)
        self.cmd.box[:, 8:14, 0] = torch.arange(6)*.3 + .8
        self.cmd.box[:, 8:14, 1] = torch.tensor([.2, -.2]*3)
        self.cmd.box[:, 8:14, 2] = self.cmd.box[:, 8:14, 4] = .2
        self.cmd.box[:, 0, 0] = .20
        self.cmd.box[:, 1, 0] = 2.90
        self.cmd.box[:, :2, 2] = .80
        self.command_manager = SimpleNamespace(get_term=lambda _: self.cmd)
        self.termination_manager = SimpleNamespace(get_term=lambda _: torch.arange(20) != 2,
                                                   time_outs=torch.arange(20) == 3)

    def reset(self):
        self.i = 0
        return None, None

    def _reset_idx(self, ids):
        pass

    def step(self, _):
        feet = self.cmd.robot.data.body_pos_w
        feet[:, :, :2] = self.cmd.box[:, None, 8 + min(5, self.i // 2), :2]
        feet[:, :, 2] = .2765
        feet[0] = 0.
        if self.i == 12:
            self._reset_idx(torch.arange(20))
        self.i += 1
        return None, None, None, None


class TestBenchmark(unittest.TestCase):
    def test_flat_first_episode_only(self):
        env = FakeEnv()
        original = env.step

        def step(action):
            # 平地第一台在首轮第 2 帧和第 4 帧重复重置，只计一次。
            if env.i in (1, 3):
                env._reset_idx(torch.tensor([13]))
            result = original(action)
            # 左右桩交替，12 台有效障碍环境的四个轮子都向内偏 20 mm。
            env.cmd.robot.data.body_pos_w[1:13, :, 1] *= .9
            return result

        env.step = step
        runner = SimpleNamespace(env=env, get_inference_policy=lambda: lambda _: None,
                                 alg=SimpleNamespace(actor_critic=torch.nn.Identity()))
        result = benchmark(runner, 14, rounds=2, full_flat=True)
        self.assertEqual(result["flat_episodes"], 14)
        self.assertEqual(result["flat_bad_orientation"], 14)
        self.assertEqual(result["flat_survived"], 0)
        self.assertEqual(result["wheel_y"]["landing"]["count"], 2 * 12 * 4 * 6)
        self.assertEqual(result["wheel_y"]["support"]["count"], 2 * 12 * 4 * 12)
        for values in result["wheel_y"].values():
            self.assertAlmostEqual(values["inward_mm"], 20., places=3)
            self.assertAlmostEqual(values["p95_mm"], 20., places=3)

    def test_focus_step(self):
        result = dict(episodes=208, step_releases=[208, 208, 201, 190, 181, 175, 0],
                      step_stats={"settled": [208, 200, 190, 181, 175, 0, 0]})
        self.assertEqual(focus_step(result), 5)
        result["step_stats"]["settled"][2:] = [197, 182, 176, 166, 0]
        self.assertEqual(focus_step(result), -1)

    def test_early_failures(self):
        result = dict(episodes=208, step_releases=[208, 208, 0], step_stats={"settled": [208, 0, 0]})
        self.assertEqual(focus_step(result), 1)
        result.update(step_releases=[208, 0, 0], step_stats={"settled": [0, 0, 0]})
        self.assertEqual(focus_step(result), 0)

    def test_end_platform_milestones(self):
        env = FakeEnv()
        cmd = env.cmd
        cmd.centers = cmd.box[:, 8:14, :3].clone()
        cmd.box[:, 1, 4] = .2
        cmd.plan = SimpleNamespace(index=torch.full((20,), 15), order=torch.tensor([[3, 7]]*16))
        cmd.target[:, 3] = 1.
        original = env.step

        def step(action):
            result = original(action)
            if env.i == 3:
                cmd.robot.data.body_pos_w[1:, 3] = torch.tensor([2.64, -.2, .2765])
                cmd.plan.index.fill_(16)
                cmd.target.zero_()
            return result

        env.step = step
        runner = SimpleNamespace(env=env, get_inference_policy=lambda: lambda _: None,
                                 alg=SimpleNamespace(actor_critic=torch.nn.Identity()))
        result = benchmark(runner, 101, rounds=1)
        self.assertEqual(result["step_stats"]["settled"][15], 12)

    def test_strict_swing(self):
        env = FakeEnv()
        env.cmd.centers = env.cmd.box[:, 8:14, :3].clone()
        env.cmd.plan = SimpleNamespace(index=torch.zeros(20, dtype=torch.long), order=torch.tensor([[0, 0]]*16))
        env.cmd.target[:, 0] = env.cmd.target[:, 7] = 1.
        env.cmd.robot.data.root_pos_w[:, 0] = 1.
        original = env.step
        loaded = torch.ones(20, 4, dtype=torch.bool)
        env.cmd.loaded = lambda: loaded

        def step(action):
            result = original(action)
            loaded.fill_(True)
            if env.i == 1:
                env.cmd.plan.index.zero_()
            if env.i == 2:
                loaded[:, 0] = False
                loaded[4, 1] = False
                env.cmd.plan.index.fill_(1)
                env.cmd.robot.data.body_pos_w[~loaded] = torch.tensor([.8, .2, .33])
                loaded[4, 2] = False
            return result

        env.step = step
        runner = SimpleNamespace(env=env, get_inference_policy=lambda: lambda _: None,
                                 alg=SimpleNamespace(actor_critic=torch.nn.Identity()))
        result = benchmark(runner, 101)
        self.assertEqual(result["passed"], 18)
        self.assertEqual(result["single_swing_passed"], 16)
        self.assertEqual(result["gait_frames"]["multi_lift"], 2)
        self.assertEqual(result["off_target_by_step_leg"][0], [0, 2, 0, 0])
        self.assertEqual(result["off_target_by_step_leg"][1], [0, 0, 0, 0])
        self.assertEqual(result["missing_support_by_step_leg"][0], [0, 0, 2, 0])

    def test_all_steps_must_lift(self):
        env = FakeEnv()
        cmd = env.cmd
        cmd.centers = cmd.box[:, 8:14, :3].clone()
        cmd.robot.data.root_pos_w[:, 0] = 1.
        cmd.plan = SimpleNamespace(index=torch.zeros(20, dtype=torch.long), order=torch.tensor([[0, 0]]*16))
        cmd.target[:, 0] = 1.
        loaded = torch.ones(20, 4, dtype=torch.bool)
        cmd.loaded = lambda: loaded

        def step(action):
            if env.i == 16:
                env._reset_idx(torch.arange(20))
                return None, None, None, None
            feet = cmd.robot.data.body_pos_w
            feet[:, :, :2] = cmd.box[:, None, 8 + min(5, env.i // 2), :2]
            feet[:, :, 2] = .2765
            loaded[:, 0] = False
            feet[:, 0, 2] += .045
            if env.i == 5:
                # 只有一个回合在第 6 步净空不足，普通单腿判据不会剔除它。
                feet[4, 0, 2] = .28
            cmd.plan.index += 1
            env.i += 1
            return None, None, None, None

        env.step = step
        runner = SimpleNamespace(env=env, get_inference_policy=lambda: lambda _: None,
                                 alg=SimpleNamespace(actor_critic=torch.nn.Identity()))
        result = benchmark(runner, 101, rounds=1)
        self.assertEqual(result["single_swing_passed"], 10)
        self.assertEqual(result["all_steps_lifted_passed"], 9)
        self.assertEqual(result["all_steps_clean_passed"], 9)

    def test_full_course(self):
        env = FakeEnv()
        runner = SimpleNamespace(env=env, get_inference_policy=lambda: lambda _: None,
                                 alg=SimpleNamespace(actor_critic=torch.nn.Identity()))
        result = benchmark(runner, 101)
        self.assertEqual(result["episodes"], 26)
        self.assertEqual(result["passed"], 18)
        self.assertEqual(result["contacts_histogram"], [2, 0, 0, 0, 0, 0, 24])
        self.assertEqual(env.cmd.level, 0)
        self.assertEqual(env.cmd.windows, 1)


if __name__ == "__main__":
    unittest.main()
