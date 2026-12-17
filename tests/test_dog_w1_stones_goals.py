"""终点判定与渐进式终点奖励的张量级回归测试。"""

import importlib.util
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1/stones_goal_math.py"
SPEC = importlib.util.spec_from_file_location("stones_goal_math_test", SOURCE)
GOAL_MATH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOAL_MATH)

END_X = 3.1
PLATFORM_SIZE = 1.2


class StonesGoalTests(unittest.TestCase):
    def test_front_support_correction_only_during_stance(self):
        dz = torch.tensor([[0., .002, .006, .015, .015, .015, .10, .10]])
        vz = torch.tensor([[0., 1., 0., 0., 1., -1., 0., 0.]])
        lift = torch.zeros_like(dz)
        lift[0, -1] = .001
        force = GOAL_MATH.front_support_correction(dz, vz, lift)
        torch.testing.assert_close(force, torch.tensor([[0., 0., 3., 12., 18., 6., 35., 0.]]))


    def make_state(self):
        env_xy = torch.tensor([[END_X, 0.0]])
        wheel_xy = torch.tensor([[[2.88, 0.20], [3.32, -0.20],
                                  [2.88, 0.20], [3.32, -0.20]]])
        contacts = torch.ones(1, 4, dtype=torch.bool)
        linear = torch.zeros(1, 3)
        angular = torch.zeros(1, 3)
        gravity = torch.tensor([[0.0, 0.0, -1.0]])
        return env_xy, wheel_xy, contacts, linear, angular, gravity

    def test_stable_four_wheel_platform_pose_satisfies_success_predicate(self):
        env_xy, wheel_xy, contacts, linear, angular, gravity = self.make_state()
        valid = GOAL_MATH.goal_valid(
            env_xy, wheel_xy, contacts, linear, angular, gravity[:, 2], END_X, PLATFORM_SIZE,
        )
        self.assertTrue(valid.item())

    def test_outside_wheel_and_excess_speed_block_success(self):
        env_xy, wheel_xy, contacts, linear, angular, gravity = self.make_state()
        wheel_xy[0, 0, 0] = END_X - PLATFORM_SIZE
        self.assertFalse(GOAL_MATH.goal_valid(
            env_xy, wheel_xy, contacts, linear, angular, gravity[:, 2], END_X, PLATFORM_SIZE,
        ).item())
        wheel_xy[0, 0, 0] = 2.88
        linear[0, 0] = 0.3
        self.assertFalse(GOAL_MATH.goal_valid(
            env_xy, wheel_xy, contacts, linear, angular, gravity[:, 2], END_X, PLATFORM_SIZE,
        ).item())

    def test_near_goal_has_dense_score_and_far_pose_has_none(self):
        env_xy, wheel_xy, contacts, linear, angular, gravity = self.make_state()
        env_xy[0, 0] = END_X - 0.6
        near = GOAL_MATH.goal_approach_score(
            env_xy, wheel_xy, contacts, gravity, linear, angular, END_X, PLATFORM_SIZE,
        )
        self.assertGreater(near.item(), 0.0)
        env_xy[0, 0] = END_X - 1.0
        far = GOAL_MATH.goal_approach_score(
            env_xy, wheel_xy, contacts, gravity, linear, angular, END_X, PLATFORM_SIZE,
        )
        self.assertEqual(far.item(), 0.0)

    def test_dense_score_increases_with_wheel_support_and_stability(self):
        env_xy, wheel_xy, contacts, linear, angular, gravity = self.make_state()
        wheel_xy[0, 0, 0] = END_X - 0.6
        contacts[0, 0] = False
        unstable = GOAL_MATH.goal_approach_score(
            env_xy, wheel_xy, contacts, gravity, linear, angular, END_X, PLATFORM_SIZE,
        )
        wheel_xy[0, 0, 0] = 2.88
        contacts[0, 0] = True
        stable = GOAL_MATH.goal_approach_score(
            env_xy, wheel_xy, contacts, gravity, linear, angular, END_X, PLATFORM_SIZE,
        )
        self.assertGreater(stable.item(), unstable.item())

    def test_overspeed_only_penalizes_stone_group_excess(self):
        penalty = GOAL_MATH.overspeed_excess(
            commanded_forward_speed=torch.tensor([0.20, 0.20, 0.20]),
            actual_forward_speed=torch.tensor([0.20, 1.00, 1.00]),
            flat=torch.tensor([False, False, True]),
            allowance=0.05,
        )
        self.assertEqual(penalty[0].item(), 0.0)
        self.assertAlmostEqual(penalty[1].item(), 0.75 ** 2)
        self.assertEqual(penalty[2].item(), 0.0)

    def test_backward_motion_penalty_is_masked_for_flat_group(self):
        penalty = GOAL_MATH.backward_speed_excess(
            torch.tensor([0.10, -0.50, -0.50]),
            torch.tensor([False, False, True]), allowance=0.05,
        )
        self.assertEqual(penalty[0].item(), 0.0)
        self.assertAlmostEqual(penalty[1].item(), 0.45 ** 2)
        self.assertEqual(penalty[2].item(), 0.0)

    def test_lateral_speed_penalty_is_masked_for_flat_group(self):
        penalty = GOAL_MATH.lateral_speed_penalty(
            torch.tensor([0.0, 0.30, -0.30]), torch.tensor([False, False, True]),
        )
        self.assertAlmostEqual(penalty[0].item(), 0.0)
        self.assertAlmostEqual(penalty[1].item(), 0.09)
        self.assertAlmostEqual(penalty[2].item(), 0.0)

    def test_lane_deviation_penalty_keeps_gradient_far_from_centerline(self):
        penalty = GOAL_MATH.lane_deviation_penalty(
            torch.tensor([0.0, -0.22, 0.45]), torch.tensor([False, False, True]),
        )
        self.assertAlmostEqual(penalty[0].item(), 0.0)
        self.assertAlmostEqual(penalty[1].item(), 0.22 ** 2)
        self.assertEqual(penalty[2].item(), 0.0)

    def test_foothold_schedule_keeps_three_wheels_available_for_support(self):
        lengths = torch.tensor([4, 4, 6, 7])
        index = torch.tensor([[0, 0, 1, 1]])
        expected = [0, 2, 2, 1, 3, 3, 3, 0, 2, 1, 3, 0, 2, 1, 3, 0, 2, 1, 3]
        for foot in expected:
            allowed = GOAL_MATH.ordered_foothold_eligibility(index, lengths)
            self.assertEqual(allowed.sum().item(), 1)
            self.assertTrue(allowed[0, foot].item(), msg=f"阶段 {foot} 不可达，索引={index.tolist()}，允许={allowed.tolist()}")
            index[0, foot] += 1
        self.assertTrue(torch.equal(index, lengths[None, :]))

    def test_reset_schedule_is_reachable_from_platform_anchors(self):
        lengths = torch.tensor([4, 4, 6, 7])
        index = torch.tensor([[0, 0, 1, 1]])
        allowed = GOAL_MATH.ordered_foothold_eligibility(index, lengths)
        self.assertEqual(allowed.sum().item(), 1)
        self.assertTrue(allowed[0, 0].item())

    def test_front_and_rear_share_lane_and_reserve_opposite_stone_halves(self):
        stones = torch.tensor([
            [0.80, 0.20], [1.10, -0.20], [1.40, 0.20],
            [1.70, -0.20], [2.00, 0.20], [2.30, -0.20],
        ])
        front_left, front_right, rear_left, rear_right = GOAL_MATH.split_lane_foothold_targets(stones)
        torch.testing.assert_close(front_left[:, 1], rear_left[:, 1])
        torch.testing.assert_close(front_right[:, 1], rear_right[:, 1])
        self.assertTrue(torch.all(front_left[:, 0] > rear_left[:, 0]).item())
        self.assertTrue(torch.all(front_right[:, 0] > rear_right[:, 0]).item())
        self.assertAlmostEqual(front_left[0, 0].item() + 0.05, 0.84, places=6)
        self.assertAlmostEqual(rear_left[0, 0].item() + 0.05, 0.76, places=6)

    def test_initial_stance_uses_contact_height_and_platform_coverage(self):
        contact = torch.tensor([[True, True, True, True]])
        wheel_xy = torch.tensor([[[0.50, 0.20], [0.50, -0.20],
                                  [0.05, 0.20], [0.05, -0.20]]])
        wheel_z = torch.full((1, 4), 0.3765)
        valid = GOAL_MATH.initial_stance_valid(contact, wheel_xy, wheel_z, 1.2, 0.3765, 0.0765)
        self.assertTrue(valid.all().item())
        contact[0, 2] = False
        self.assertFalse(GOAL_MATH.initial_stance_valid(
            contact, wheel_xy, wheel_z, 1.2, 0.3765, 0.0765,
        )[0, 2].item())

    def test_foothold_does_not_advance_before_reaching_plan_target(self):
        error = torch.tensor([0.13, 0.08, 0.04])
        tolerance = torch.full_like(error, 0.08)
        self.assertEqual(
            GOAL_MATH.foothold_target_reached(error, tolerance).tolist(),
            [False, True, True],
        )

    def test_eligible_swing_phase_starts_before_contact_is_lost(self):
        phase = torch.zeros(2)
        eligible = torch.tensor([True, False])
        for _ in range(5):
            phase = GOAL_MATH.advance_swing_phase(phase, eligible, 0.02, 0.35)
        self.assertAlmostEqual(phase[0].item(), 0.10, places=6)
        self.assertEqual(phase[1].item(), 0.0)
        phase = GOAL_MATH.advance_swing_phase(
            torch.full((1,), 0.34), torch.tensor([True]), 0.02, 0.35,
        )
        self.assertAlmostEqual(phase.item(), 0.35, places=6)

    def test_damped_ik_delta_tracks_cartesian_error_and_respects_step_limit(self):
        jacobian = torch.eye(3).unsqueeze(0)
        error = torch.tensor([[0.20, -0.05, 0.08]])
        delta = GOAL_MATH.damped_ik_joint_delta(jacobian, error, damping=0.15, max_step=0.04)
        expected = torch.tensor([[0.04, -0.04, 0.04]])
        torch.testing.assert_close(delta, expected, atol=1e-6, rtol=0)

    def test_base_contact_allows_short_upright_recovery_only(self):
        touching = torch.tensor([True, True, True, False])
        recovery_pose = torch.tensor([True, True, False, True])
        elapsed = torch.tensor([0.10, 0.50, 0.0, 0.8])
        failed = GOAL_MATH.base_contact_grace_failed(touching, recovery_pose, elapsed, 0.50)
        self.assertEqual(failed.tolist(), [False, True, True, False])

    def test_success_event_requires_stable_window_and_fires_once(self):
        hold = torch.zeros(1)
        finished = torch.zeros(1, dtype=torch.bool)
        events = []
        for _ in range(20):
            hold, event, finished = GOAL_MATH.advance_goal_hold(
                torch.ones(1, dtype=torch.bool), hold, finished, 0.02,
            )
            events.append(event.item())
        self.assertEqual(sum(events), 1)
        self.assertTrue(finished.item())
        hold, event, finished = GOAL_MATH.advance_goal_hold(
            torch.ones(1, dtype=torch.bool), hold, finished, 0.02,
        )
        self.assertFalse(event.item())

    def test_upright_base_contact_recovers_anywhere_but_fallen_or_long_contact_fails(self):
        touching = torch.tensor([True, True, True, False])
        recovery_pose = torch.tensor([True, True, False, True])
        elapsed = torch.tensor([0.20, 0.50, 0.0, 1.0])
        failed = GOAL_MATH.base_contact_grace_failed(touching, recovery_pose, elapsed, 0.50)
        self.assertEqual(failed.tolist(), [False, True, True, False])



if __name__ == "__main__":
    unittest.main()
