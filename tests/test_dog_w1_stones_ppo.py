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
from stones_test.stones_perception import StaticLidar, SingleTarget, FixedTarget, FIXED_TOPS, six_positions, tail_positions

him = types.ModuleType("stones_him_test")
him.__path__ = [str(Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/him")]
sys.modules["stones_him_test"] = him
from stones_him_test.stones_symmetry import StonesSymmetry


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
        self.quat = torch.tensor([[1., 0., 0., 0.]]).expand(3, -1)
        self.contact = torch.ones(3, 4, dtype=torch.bool)
        self.plan = SingleTarget(3, "cpu")
        top = torch.tensor([[.2], [.2], [-1.]])
        side = torch.tensor([[.20], [-.20], [.20]])
        boxes = [(0., 0., 1.2, top-.2, top), (.805, side, .29, top-.2, top),
                 (1.045, -side, .29, top-.2, top), (1.85, 0., 1.2, top-.2, top)]
        self.lidar = StaticLidar(3, "cpu", .02, 42, boxes)

    def observe(self):
        grid, safe = self.lidar.crop(self.pos, self.quat, self.yaw)
        return self.plan.select(self.lidar, grid, safe, self.pos, self.yaw, self.contact)

    def test_mirror_lock_reset_and_memory(self):
        for i in range(31):
            self.pos[:, 0] = .0075 * i
            goal = self.observe()
        self.assertTrue(torch.equal(goal[:, :4], torch.eye(4)[[0, 1, 2]] * torch.tensor([[1], [1], [0]])), (goal, self.lidar.gap, self.lidar.exit))
        self.assertTrue((self.plan.point[:2, 0] - .805).abs().max() < .11, self.plan.point)
        self.assertFalse(goal[2].any())
        self.pos[:, 0] += .15
        self.lidar.tick += 201
        new = self.observe()
        torch.testing.assert_close(new[:2, 4], goal[:2, 4] - .15)
        self.plan.reset([0])
        self.assertEqual(self.plan.active.tolist(), [False, True, False])

    def test_short_approach_and_crouch(self):
        self.pos[:, 0] = .12
        for i in range(21):
            if i == 3:
                self.pos[:, 2] -= .09
            self.pos[:, 0] += .004
            goal = self.observe()
        self.assertTrue(goal[:2, 7].all(), goal)
        self.assertTrue((self.plan.point[:2, 2] - .2).abs().max() < .001)
        self.assertFalse(goal[2].any())
        self.assertTrue((self.lidar.exit[:2] - 1.25).abs().max() < .1)
        self.lidar.reset([0])
        self.assertFalse(self.lidar.count[0].any())
        self.assertTrue(self.lidar.count[1].any())
        self.assertTrue(self.lidar.gap[0].isinf())

    def test_rear_reuses_vacated_stone(self):
        # 先积累首桩回波，再模拟前轮已经进入终台，后轮需要接替。
        for _ in range(31):
            self.pos[:, 0] = 0.
            self.observe()
        self.plan.reset([0, 1, 2])
        self.plan.last[:, :2] = 1.36
        self.pos[:, 0] = .98
        goal = self.observe()
        self.assertTrue(goal[0, 2] and goal[1, 3], goal)
        self.assertTrue((self.plan.point[:2, 0] - .805).abs().max() < .11)

    def test_rear_handoff_before_front_vacates(self):
        self.pos[:, 0] = 0.
        for _ in range(31):
            self.observe()
        self.plan.reset([0, 1, 2])
        self.plan.last[:2, :2] = torch.tensor([[.74, .99], [.99, .74]])
        self.pos[:, 0] = .64
        goal = self.observe()
        self.assertTrue(goal[0, 2] and goal[1, 3], goal)
        self.assertFalse(goal[2].any())
        self.assertTrue((self.plan.point[:2, 0] < .805).all())

    def test_mirror_inverse_and_reset(self):
        m = StonesSymmetry(3, "cpu")
        obs = torch.randn(3, 354)
        critic = torch.randn(3, 24646)
        target = critic[:, -8:]
        target.zero_()
        target[0, [0, 7]] = 1.
        target[1, [1, 7]] = 1.
        m.select(target, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(m.flip.tolist(), [True, False, False])
        mirrored = m.critic(critic)
        self.assertEqual(mirrored[0, -7], 1.)
        torch.testing.assert_close(mirrored[1:], critic[1:])
        torch.testing.assert_close(m.critic(mirrored), critic)
        torch.testing.assert_close(m.history(m.history(obs)), obs)
        torch.testing.assert_close(m.action(m.action(obs[:, :16])), obs[:, :16])
        m.select(target.flip(0), torch.tensor([True, False, False]))
        self.assertEqual(m.flip.tolist(), [False, False, True])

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
        self.assertFalse(plan.select(None, None, None, self.pos, self.yaw, self.contact).any())

    def test_fixed_sequence_and_reset(self):
        plan = FixedTarget(3, "cpu")
        plan.enabled[2] = False
        self.assertEqual(FIXED_TOPS, ((.8,.2,.2),(1.1,-.2,.2),(1.4,.2,.2),
                                      (1.7,-.2,.2),(2.,.2,.2),(2.3,-.2,.2)))
        for step, (leg, stone) in enumerate([(0,0),(1,1),(2,0),(0,2),(3,1),(1,3),(2,2),(0,4),
                                              (3,3),(1,5),(2,4),(0,6),(3,5),(1,7),(2,6),(3,7)]):
            self.assertEqual(plan.order[step].tolist(), [leg, stone])
            for _ in range(3):
                plan.confirm(self.contact, self.pos, error=torch.zeros(3))
            self.pos[:, 0] = plan.knots[step, 0]
            target = plan.select(self.lidar, None, None, self.pos, self.yaw, self.contact)
            self.assertTrue(target[:2, leg].all())
            self.assertEqual(plan.swing_frames.tolist(), [1, 1, 0])
            self.assertFalse(target[2].any())
            torch.testing.assert_close(target[:2, 4:7] + self.pos[:2], plan.landings[step].expand(2, -1))
            self.contact[:, leg] = False
            plan.confirm(self.contact, self.pos, error=torch.zeros(3))
            self.contact[:] = True
            for _ in range(3):
                plan.confirm(self.contact, self.pos, error=torch.zeros(3))
            self.assertFalse(plan.select(None, None, None, self.pos, self.yaw, self.contact).any())
        plan.reset([0])
        self.assertEqual(plan.index.tolist(), [0, 16, 0])

    def test_overlap_does_not_bypass_contact(self):
        plan = FixedTarget(3, "cpu")
        plan.active[:] = True
        plan.air[:] = True
        for _ in range(3):
            plan.confirm(self.contact, self.pos, error=torch.zeros(3))
        self.pos[:, 0] = .45
        self.assertFalse(plan.select(None, None, None, self.pos, self.yaw, self.contact).any())
        self.contact[0, 2] = False
        plan.confirm(self.contact, self.pos, error=torch.zeros(3))
        goal = plan.select(None, None, None, self.pos, self.yaw, self.contact)
        self.assertFalse(goal[0].any())
        self.assertTrue(goal[1:, 1].all())

    def test_no_early_lift_or_rolling_switch(self):
        plan = FixedTarget(3, "cpu")
        self.contact[0, 1] = False
        self.pos[:, 0] = .32
        for _ in range(8):
            plan.confirm(self.contact, self.pos, error=torch.zeros(3))
            target = plan.select(None, None, None, self.pos, self.yaw, self.contact)
        self.assertFalse(target[0].any())
        self.assertTrue(target[1:, 0].all())
        self.assertFalse(plan.index.any())
        self.assertEqual(plan.swing_frames.tolist(), [0, 6, 6])
        plan.reset([1])
        self.assertEqual(plan.swing_frames.tolist(), [0, 0, 6])

    def test_knee_recovery_and_flat_bypass(self):
        swing = torch.eye(4, dtype=torch.bool)
        leg = torch.tensor([1., -1., 1., -1.])
        q = torch.zeros(4, 4)
        raw = -leg.expand_as(q)
        enabled = torch.tensor([True, True, True, False])
        load = (~swing).float()*10.
        result = guard_knees(raw, q, leg, enabled, swing, load)
        torch.testing.assert_close(result, raw)
        lost = guard_knees(raw, q, leg, enabled, swing, torch.zeros_like(q))
        self.assertTrue((lost[:3].abs() < raw[:3].abs()).all())
        torch.testing.assert_close(lost[3], raw[3])
        self.assertTrue(((lost - raw).abs() <= .10001).all())
        extension = guard_knees(-raw, q, leg, enabled, swing, torch.zeros_like(q))
        torch.testing.assert_close(extension, -raw)

    def test_current_target_mirror(self):
        m = StonesSymmetry(2, "cpu")
        m.per_target = True
        goal = torch.eye(8)[[0, 3]]
        goal[:, 7] = 1.
        reset = torch.zeros(2, dtype=torch.bool)
        m.select(goal, reset)
        self.assertEqual(m.flip.tolist(), [True, False])
        m.select(goal.flip(0), reset)
        self.assertEqual(m.flip.tolist(), [False, True])
        m.select(torch.zeros_like(goal), reset)
        self.assertEqual(m.flip.tolist(), [False, True])
        m.select(torch.zeros_like(goal), ~reset)
        self.assertFalse(m.flip.any())

    def test_encoder_gate(self):
        self.plan.leg[:] = torch.tensor([0, 1, 2])
        self.plan.active[:] = True
        self.plan.point[:, 0] = self.pos[:, 0] + torch.tensor([.257, .257, -.15])
        thigh = .8*self.plan.side.expand(3, 4)
        err = self.plan.reach_error(self.pos, self.yaw, thigh, torch.zeros_like(thigh))
        for _ in range(2):
            self.assertFalse(self.plan.confirm(self.contact, self.pos, error=err).any())
        self.assertEqual(self.plan.confirm(self.contact, self.pos, error=err).tolist(), [True, True, False])
        self.plan.reset(slice(None))
        self.assertFalse(self.plan.near_frames.any())

    def test_delayed_confirmation_expires(self):
        self.plan.active[:] = True
        self.plan.point[:, 0] = .72
        self.contact[:, 0] = False
        self.plan.confirm(self.contact, self.pos)
        self.contact[:] = True
        for _ in range(3):
            self.assertFalse(self.plan.confirm(self.contact, self.pos).any())
        self.pos[0, 0] += .10
        self.assertEqual(self.plan.confirm(self.contact, self.pos).tolist(), [True, False, False])
        for _ in range(5):
            self.assertFalse(self.plan.confirm(self.contact, self.pos).any())
        self.pos[:, 0] += .10
        self.assertFalse(self.plan.confirm(self.contact, self.pos).any())

    def test_release_between_control_steps(self):
        self.plan.active[:] = True
        self.plan.point[:, 0] = .67
        release = torch.zeros_like(self.contact)
        release[0, 0] = True
        release[1, 1] = True
        self.assertFalse(self.plan.confirm(self.contact, self.pos, release).any())
        for _ in range(3):
            self.assertFalse(self.plan.confirm(self.contact, self.pos).any())
        self.assertEqual(self.plan.confirm(self.contact, self.pos).tolist(), [True, False, False])

    def test_tail_layout(self):
        d = torch.linspace(0., 1., 101)
        xy, end = tail_positions(d, torch.ones_like(d))
        ref, goal = six_positions(torch.ones_like(d), torch.ones_like(d))
        torch.testing.assert_close(xy[:, :3], ref[:, :3])
        torch.testing.assert_close(xy[-1], ref[-1])
        torch.testing.assert_close(end[-1], goal[-1])
        self.assertTrue((xy[:, 2:, 0]-xy[:, :-2, 0] >= .33999).all())

    def test_adaptive_layout(self):
        xy, end = six_positions(torch.linspace(0., 1., 101), torch.ones(101))
        self.assertTrue((xy[:, 2:, 0] - xy[:, :-2, 0] >= .32999).all())
        self.assertTrue((xy[:, 0, 0] > .70).all())
        torch.testing.assert_close(xy[-1, :, 0], torch.tensor([.8, 1.1, 1.4, 1.7, 2., 2.3]))
        torch.testing.assert_close(end[-1], torch.tensor(3.1))

    def test_confirm_only_selected_leg(self):
        self.plan.active[:] = True
        self.plan.point[:, 0] = .45
        self.contact[:, 1] = False
        self.plan.confirm(self.contact, self.pos)
        self.contact[:] = True
        for _ in range(4):
            self.assertFalse(self.plan.confirm(self.contact, self.pos).any())
        self.contact[:, 0] = False
        self.plan.confirm(self.contact, self.pos)
        self.contact[:] = True
        for i in range(3):
            self.assertEqual(self.plan.confirm(self.contact, self.pos).all().item(), i == 2)


if __name__ == "__main__":
    unittest.main()
