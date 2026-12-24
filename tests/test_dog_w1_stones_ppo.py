"""不启动仿真，直接测试无噪声首回波、单步选点和接触锁存。"""

import sys
import types
import unittest
from pathlib import Path

import torch

pkg = types.ModuleType("stones_test")
pkg.__path__ = [str(next((Path(__file__).resolve().parents[1] / "source").rglob("dog_w1/stones_perception.py")).parent)]
sys.modules["stones_test"] = pkg
from stones_test.stones_balance import balance_cost, landing_bonus, update_coverage, guard_knees, support_margin
from stones_test.stones_perception import FixedTarget, FIXED_TOPS

him = types.ModuleType("stones_him_test")
him.__path__ = [str(Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/him")]
sys.modules["stones_him_test"] = him
from stones_him_test.him_actor_critic import StaticMapEncoder


class StaticMapTests(unittest.TestCase):
    def test_static_features(self):
        centers = torch.tensor(FIXED_TOPS)
        model = StaticMapEncoder(torch.ones(86, 24), centers, 154, 8)
        x = torch.zeros(3, 13)
        x[:2, 3] = 1.
        x[1, 0] = 1.25
        x[1, -1] = 1.
        features = model(x)
        torch.testing.assert_close(features, torch.jit.script(model)(x))
        torch.testing.assert_close(features[0, :123], features[1, :123])
        torch.testing.assert_close(features[:, 123:128], x[:, :5])
        torch.testing.assert_close(features[:2, 128:146], centers.flatten().expand(2, -1))
        torch.testing.assert_close(features[:, -8:], x[:, 5:])
        self.assertFalse(features[2].any())
        self.assertFalse(model.centers.requires_grad or model.elevation.requires_grad)
        self.assertTrue(features[0, :123].any())


class BalanceTests(unittest.TestCase):
    def test_support_margin(self):
        feet = torch.tensor([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]]).expand(3, -1, -1)
        base = torch.tensor([[0.,.5], [0.,0.], [0.,-.5]])
        margins = support_margin(feet, base, torch.tensor([[0,2,3]]).expand(3, -1))
        self.assertGreater(margins[0], 0.)
        self.assertEqual(margins[1], 0.)
        self.assertLess(margins[2], 0.)

    def test_recovery_and_mirror(self):
        y = torch.tensor([.16, .16, -.16, .02])
        vy = torch.tensor([.4, -.4, -.4, .4])
        cost = balance_cost(y, vy, torch.full((4, 4), .28), torch.full((4,), 2))
        self.assertGreater(cost[0], cost[1])
        self.assertEqual(cost[0], cost[2])
        self.assertEqual(cost[3], 0.)

    def test_landing_requires_support(self):
        landed = torch.zeros(4, 4, 6, dtype=torch.bool)
        landed[:3, 1, 3] = True
        bonus = landing_bonus(landed.any(1), landed, landed.float(),
                              torch.tensor([1, 2, 3, 3]), torch.zeros(4))
        self.assertEqual(bonus[0], 0.)
        self.assertGreater(bonus[2], bonus[1])
        self.assertGreater(bonus[1], 0.)
        self.assertEqual(bonus[3], 0.)

    def test_same_wheel_two_frames(self):
        prev = torch.zeros(2, 4, 6, dtype=torch.bool)
        prev[:, 0, :] = True
        current = prev.clone()
        current[1, :, 5] = torch.tensor([False, True, False, False])
        covered = update_coverage(prev, torch.zeros(2, 6, dtype=torch.bool), current)
        self.assertEqual(covered.all(1).tolist(), [True, False])
        self.assertTrue(update_coverage(current, covered, current).all())


class SingleStepTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.pos = torch.tensor([[.22, 0., .56], [.22, 0., .56], [.22, 0., .36]])
        self.yaw = torch.zeros(3)
    def test_reference_arc_and_map(self):
        plan = FixedTarget(16, "cpu")
        plan.index[:] = torch.arange(16)
        plan.active.fill_(True)
        px, dz = plan.reference(plan.knots[:, :2].mean(1))
        torch.testing.assert_close(plan.points, torch.tensor(FIXED_TOPS))
        torch.testing.assert_close(dz.sum(1), torch.full((16,), .075))
        self.assertTrue(((dz > .001).sum(1) == 1).all())
        torch.testing.assert_close(px[plan.rows, plan.order[:, 0]], plan.knots[:, 2:].mean(1))
        torch.testing.assert_close(plan.landings[:, 0], torch.tensor([
            .74,1.04,.722,1.34,1.022,1.64,1.322,1.94,1.622,2.24,1.922,2.54,2.222,2.64,2.54,2.62]))
        self.assertTrue((plan.knots[1:, 0] >= plan.knots[:-1, 1]).all())

    def test_residual_mileage_gate(self):
        plan = FixedTarget(17, "cpu")
        plan.index[:] = torch.arange(17)
        torch.testing.assert_close(plan.travel_limit()[:16], plan.knots[:, 0])
        self.assertTrue(plan.travel_limit()[-1].isinf())
        plan.active[:16] = True
        torch.testing.assert_close(plan.travel_limit()[:16], plan.knots[:, 1])
        self.assertTrue((plan.travel_limit()[:15] < plan.knots[1:, 0]).all())
        plan.reset([2, 16])
        torch.testing.assert_close(plan.travel_limit()[[2, 16]], torch.tensor([.32, .32]))

    def test_center_start_and_braking(self):
        from stones_test.stones_planner import braking_profile, STOP_X
        plan = FixedTarget(3, "cpu")
        plan.course.roll_start = 0.
        plan.course.first = torch.tensor([.257, .257, -.257, -.257])
        x, v = braking_profile(torch.tensor([0., STOP_X, STOP_X+.50]))
        px, lift, _ = plan.course.path(x)
        torch.testing.assert_close(px[0], plan.course.first)
        torch.testing.assert_close(px[-1], plan.course.last)
        self.assertFalse(lift.any())
        self.assertAlmostEqual(v[-1].item(), 0., places=5)

    def test_rolling_clearance(self):
        plan = FixedTarget(16016, "cpu")
        plan.index[:] = torch.arange(16).repeat_interleave(1001)
        plan.active.fill_(True)
        begin, end = plan.knots[plan.index, :2].unbind(1)
        x = torch.lerp(begin, end, torch.linspace(0., 1., 1001).repeat(16))
        px, dz = plan.reference(x)
        gap = px[:, :2] - px[:, 2:]
        self.assertGreaterEqual(gap.min().item(), .153)
        self.assertTrue(((dz > .001).sum(1) <= 1).all())

    def test_wait_for_mileage(self):
        plan = FixedTarget(3, "cpu")
        plan.settled.fill_(3)
        self.pos[:, 0] = .16
        self.assertFalse(plan.select(self.pos, self.yaw).any())

    def test_fixed_sequence_and_reset(self):
        plan = FixedTarget(3, "cpu")
        plan.enabled[2] = False
        self.assertEqual(FIXED_TOPS, ((.8,.2,.2),(1.1,-.2,.2),(1.4,.2,.2),
                                      (1.7,-.2,.2),(2.,.2,.2),(2.3,-.2,.2)))
        for step, (leg, stone) in enumerate([(0,0),(1,1),(2,0),(0,2),(3,1),(1,3),(2,2),(0,4),
                                              (3,3),(1,5),(2,4),(0,6),(3,5),(1,7),(2,6),(3,7)]):
            self.assertEqual(plan.order[step].tolist(), [leg, stone])
            self.pos[:, 0] = plan.knots[step, 0]
            target = plan.select(self.pos, self.yaw)
            self.assertTrue(target[:2, leg].all())
            self.assertEqual(plan.swing_frames.tolist(), [1, 1, 0])
            self.assertFalse(target[2].any())
            torch.testing.assert_close(target[:2, 4:7] + self.pos[:2], plan.landings[step].expand(2, -1))
            self.assertFalse(plan.confirm(self.pos).any())
            self.pos[:, 0] = plan.knots[step, 1]
            for _ in range(plan.settle_frames - 1):
                self.assertFalse(plan.confirm(self.pos).any())
            self.assertEqual(plan.confirm(self.pos).tolist(), [True, True, False])
        plan.reset([0])
        self.assertEqual(plan.index.tolist(), [0, 16, 0])

    def test_mileage_only_ignores_contact(self):
        plan = FixedTarget(3, "cpu")
        self.pos[:, 0] = .32
        target = plan.select(self.pos, self.yaw)
        self.assertTrue(target[:, 0].all())
        self.assertTrue(target[:, 7].all())
        self.assertFalse(plan.confirm(self.pos).any())
        self.pos[0, 0] = .44
        for _ in range(plan.settle_frames - 1):
            self.assertFalse(plan.confirm(self.pos).any())
        self.assertEqual(plan.confirm(self.pos).tolist(), [True, False, False])
        self.assertEqual(plan.index.tolist(), [1, 0, 0])
        self.assertEqual(plan.swing_frames.tolist(), [0, 1, 1])
        plan.reset([1])
        self.assertEqual(plan.swing_frames.tolist(), [0, 0, 1])

    def test_knee_recovery_and_flat_bypass(self):
        swing = torch.eye(4, dtype=torch.bool)
        leg = torch.tensor([1., -1., 1., -1.])
        q = torch.zeros(4, 4)
        raw = -leg.expand_as(q)
        enabled = torch.tensor([True, True, True, False])
        result = guard_knees(raw, q, leg, enabled, swing, ~swing)
        torch.testing.assert_close(result, raw)
        lost = guard_knees(raw, q, leg, enabled, swing, torch.zeros_like(swing))
        self.assertTrue((lost[:3].abs() < raw[:3].abs()).all())
        torch.testing.assert_close(lost[3], raw[3])
        self.assertTrue(((lost - raw).abs() <= .10001).all())
        extension = guard_knees(-raw, q, leg, enabled, swing, torch.zeros_like(swing))
        torch.testing.assert_close(extension, -raw)


if __name__ == "__main__":
    unittest.main()
