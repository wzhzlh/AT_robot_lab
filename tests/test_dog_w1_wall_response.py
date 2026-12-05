"""Contact latch, staged response and reward anti-exploit numerical tests."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from test_dog_w1_gait import load_namespace, make_env, torch, Manager, PARAMS

TASK = Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1"


def response_namespace():
    ns = load_namespace()
    if isinstance(torch, SimpleNamespace):
        torch.exp = np.exp
        torch.cross = lambda a, b, dim: np.cross(a, b, axis=dim)
        torch.linalg.vector_norm = lambda v, dim, keepdim=False: np.linalg.norm(v, axis=dim, keepdims=keepdim).view(type(v))
    tree = ast.parse((TASK / "wall_response.py").read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    exec(compile(tree, "wall_response.py", "exec"), ns)
    return ns


class WallResponseTest(unittest.TestCase):
    def setUp(self):
        self.ns = response_namespace()
        self.env = make_env()
        self.wall_episode = torch.tensor([True, True])
        self.env.command_manager.get_term = lambda _: SimpleNamespace(wall_episode=self.wall_episode)
        self.env.scene["robot"].data.root_pos_w = torch.tensor([[.7,0.,.35],[.7,0.,.35]])
        data = self.env.scene["robot"].data
        data.body_pos_w = torch.tensor([[[.9,.2,.08],[.9,-.2,.08],[.4,.2,.08],[.4,-.2,.08]]]*2)
        data.body_com_pos_w = data.body_pos_w.clone()
        data.body_lin_vel_w = torch.zeros(2,4,3)
        data.body_ang_vel_w = torch.zeros(2,4,3)
        data.root_ang_vel_b = torch.zeros(2,3)
        data.joint_pos = torch.zeros(2,4)
        data.default_joint_pos = torch.zeros(2,4)
        for name in ("FL", "FR", "RL", "RR", "base"):
            self.env.scene.sensors[name] = SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros(2,1,1,3)))
        cfg = SimpleNamespace(body_ids=[0,1,2,3], joint_ids=[0,1,2,3], name="contact_forces")
        self.params = dict(feet_cfg=cfg, hip_cfg=cfg, contact_cfg=cfg,
            wheel_sensors=["FL","FR","RL","RR"], trigger_sensors=["FL","FR","base"], base_sensor="base",
            wall_x=1., wall_height=.3, wall_thickness=.08, wall_length=1.8, foot_radius=.0765,
            clearance_margin=.03, contact_threshold=5., response_timeout=6., max_base_contact_time=.5,
            base_margin=.35, foot_margin=.08, lane_half_width=.55, near_margin=.2, support_tolerance=.035, stall_distance=.035, stall_grace=1., stall_ramp=1.,
            hip_outward_signs=[1.,-1.,-1.,1.], hip_target=.15, hip_sigma=.12, lift_sigma=.06,
            contact_speed_gain=1.7, wheel_speed_sigma=.2, collision_force_cap=50., **PARAMS, phase_offset=.5, stance_ratio=.55)
        self.env.extras = {"log": {}}
        self.state = self.ns["WallContactState"](SimpleNamespace(params=self.params), self.env)

        self.state._env = self.env

    def step(self):
        self.env.common_step_counter += 1
        self.state.evaluate(self.env)

    def test_randomized_wall_geometry_keeps_state_shapes(self):
        self.env.cfg = SimpleNamespace(wall_height=.3)
        self.env.scene["WallFront"] = SimpleNamespace(data=SimpleNamespace(
            root_pos_w=torch.tensor([[1.05, 0., .16], [.95, 0., .14]])))
        self.env.scene.sensors["FL"].data.force_matrix_w[:, 0, 0, 0] = -10.
        self.step()
        self.step()
        self.assertEqual(tuple(self.state.stage.shape), (2,))
        self.assertEqual(tuple(self.state.values["swing_eligible"].shape), (2, 4))

    def test_ground_contact_does_not_trigger_wall_and_latch_survives_contact_loss(self):
        self.env.scene.sensors["contact_forces"].data.current_contact_time[:] = .1
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.stage), [0,0])
        self.env.scene.sensors["FL"].data.force_matrix_w[0,0,0,0] = -10.
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.stage), [1,0])
        self.env.scene.sensors["FL"].data.force_matrix_w[:] = 0.
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.stage), [1,0])
        self.assertEqual(float(self.state.values["wheel"][0]), 0.)
        self.assertEqual(float(self.state.values["hip"][0]), 0.)  # no forward motion

    def test_roll_and_individual_wheel_gates(self):
        data = self.env.scene["robot"].data
        sensors = self.env.scene.sensors
        sensors["contact_forces"].data.current_contact_time[:] = .1
        data.body_ang_vel_w[:, :, 1] = 6.
        sensors["FL"].data.force_matrix_w[:,0,0,0] = -3.
        sensors["FR"].data.force_matrix_w[:,0,0,0] = -3.
        self.step()
        data.root_pos_w[:, 0] += .01
        self.step()
        self.assertGreater(float(self.state.values["flat_roll"][0]), 0.)
        self.assertFalse(bool(self.state.values["swing_eligible"].any()))
        sensors["FL"].data.force_matrix_w[0,0,0,0] = -8.
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.values["swing_eligible"][0]), [True, False, False, False])
        self.assertEqual(float(self.state.values["flat_roll"][0]), 0.)

    def test_first_touch_survives_contact_loss_and_hands_over(self):
        sensors = self.env.scene.sensors
        sensors["FR"].data.force_matrix_w[:, 0, 0, 0] = -10.
        self.step()
        sensors["FR"].data.force_matrix_w[:] = 0.
        sensors["FL"].data.force_matrix_w[:, 0, 0, 0] = -10.
        self.step()
        np.testing.assert_array_equal(self.state.values["swing_eligible"][0], [False, True, False, False])
        feet = self.env.scene["robot"].data.body_pos_w
        feet[:, 1, 0] = 1.1
        feet[:, 1, 2] = .42
        self.step()
        np.testing.assert_array_equal(self.state.values["swing_eligible"][0], [True, False, False, False])
        self.state.reset([0])
        self.assertFalse(bool(self.state.touch_step[0].any()))
        self.assertTrue(bool(self.state.touch_step[1].any()))

    def test_other_front_wheel_rolls_forward_during_first_contact(self):
        data = self.env.scene["robot"].data
        feet = data.body_pos_w
        feet[:, 1, 0] = .75
        data.body_ang_vel_w[:, 1, 1] = 5.
        self.env.scene.sensors["contact_forces"].data.current_contact_time[:] = .1
        self.env.scene.sensors["FL"].data.force_matrix_w[0, 0, 0, 0] = -12.
        self.step()
        feet[:, 1, 0] += .01
        self.step()
        self.assertGreater(float(self.state.values["partner_advance"][0]), 0.)
        self.assertEqual(float(self.state.values["partner_advance"][1]), 0.)
        feet[:, 1, 0] -= .01
        self.step()
        feet[:, 1, 0] += .01
        self.step()
        self.assertEqual(float(self.state.values["partner_advance"][0]), 0.)

    def test_boost_requires_loaded_forward_wheel_and_progress(self):
        data = self.env.scene["robot"].data
        self.env.command[:] = torch.tensor([[.4, 0., 0.]] * 2)
        force = self.env.scene.sensors["FL"].data.force_matrix_w
        force[:, 0, 0, 0] = -12.
        target = .4 * self.params["contact_speed_gain"]
        data.body_ang_vel_w[0, 0, 1] = target / self.params["foot_radius"]
        data.body_ang_vel_w[1, 0, 1] = .4 / self.params["foot_radius"]
        self.step()
        data.body_pos_w[:, 0, 2] += .03
        self.step()
        score = self.state.values["wheel"]
        self.assertGreater(float(score[0]), float(score[1]))
        self.assertGreater(float(score[1]), 0.)
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["wheel"]), 0.)
        data.body_ang_vel_w[:, 0, 1] *= -1.
        data.body_pos_w[:, 0, 2] += .02
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["wheel"]), 0.)

    def test_front_then_hind_crossings_pay_only_once_and_timeout(self):
        self.env.scene.sensors["FR"].data.force_matrix_w[:,0,0,0] = -10.
        self.step()
        feet = self.env.scene["robot"].data.body_pos_w
        feet[:,:2,0] = 1.1
        feet[:,:2,2] = .42
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.stage), [2,2])
        np.testing.assert_allclose(np.asarray(self.state.values["clear"]), [100.,100.])
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.values["clear"]), [0.,0.])
        self.state.elapsed[:] = 6.
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.stage), [4,4])
        self.state.reset([0])
        self.assertEqual(int(self.state.stage[0]), 0)
        self.assertFalse(bool(self.state.crossed[0].any()))
        self.assertEqual(int(self.state.stage[1]), 4)

    def test_bounded_hip_and_lift_require_progress_and_correct_stage(self):
        self.env.scene.sensors["FL"].data.force_matrix_w[:,0,0,0] = -10.
        self.step()
        data = self.env.scene["robot"].data
        data.joint_pos[:] = torch.tensor([[.15,-.15,-.15,.15]]*2)
        data.root_pos_w[:,0] += .01
        data.body_pos_w[:,:2,0] += .01
        data.body_pos_w[:,:2,2] = .4065
        self.step()
        self.assertGreater(float(self.state.values["hip"][0]),.99)
        self.assertGreater(float(self.state.values["lift"][0]),0.)
        data.root_pos_w[:,0] += .01
        data.joint_pos[:] = 2.
        self.step()
        self.assertLess(float(self.state.values["hip"][0]),.01)

    def test_whole_body_rearing_does_not_buy_lift_reward(self):
        sensors = self.env.scene.sensors
        data = self.env.scene["robot"].data
        sensors["FL"].data.force_matrix_w[:, 0, 0, 0] = -10.
        self.step()
        # env0: 45°仰起且机身与前轮同步升高（纯机身动作）；env1: 机身不动，只靠腿抬轮。
        data.projected_gravity_b[0, 0] = .7
        data.projected_gravity_b[0, 2] = -.7
        data.root_pos_w[:, 0] += .01
        data.root_pos_w[0, 2] += .12
        data.body_pos_w[0, 0, 2] += .12
        data.body_pos_w[1, 0, 2] = .4065
        self.step()
        self.assertGreater(float(self.state.values["lift"][1]), 0.)
        self.assertLess(float(self.state.values["lift"][0]), .01)
        self.assertLess(float(self.state.values["lift_progress"][0]), .01)

    def test_clean_crossing_and_late_lift(self):
        self.step()
        feet = self.env.scene["robot"].data.body_pos_w
        feet[:, :2, 0] = 1.05
        feet[0, :2, 2] = .42
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["clear"]), [0., 0.])
        feet[1, :2, 2] = .42
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["clear"]), [0., 0.])
        self.assertFalse(bool(self.state.triggered[0]))

    def test_lift_progress_requires_contact_and_latches_without_forward_motion(self):
        feet = self.env.scene["robot"].data.body_pos_w
        self.step()
        feet[:, 0, 2] += .10
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["lift_progress"]), 0.)
        self.env.scene.sensors["FL"].data.force_matrix_w[0,0,0,0] = -10.
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.values["climbing"]), [True, False])
        np.testing.assert_allclose(np.asarray(self.state.values["lift_progress"]), 0.)
        self.env.scene.sensors["FL"].data.force_matrix_w[:] = 0.
        feet[:, 0, 2] += .05
        self.step()
        self.assertGreater(float(self.state.values["lift_progress"][0]), 0.)
        self.assertEqual(float(self.state.values["lift_progress"][1]), 0.)
        self.state.reset([0])
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.values["climbing"]), [False, False])

    def test_guide_and_partial_reset_metrics(self):
        self.env.scene.sensors["FL"].data.force_matrix_w[0,0,0,0] = -10.
        self.step()
        feet = self.env.scene["robot"].data.body_pos_w
        feet[:, :2, 2] = .42
        feet[:, :2, 0] = .99
        self.step()
        self.assertGreater(float(self.state.values["traverse_guide"][0]), 0.)
        feet[:, :2, 0] = .92
        self.step()
        feet[:, :2, 0] = .99
        self.step()
        self.assertEqual(float(self.state.values["traverse_guide"][0]), 0.)
        self.state.crossed[0, :2] = True
        self.state.stage[:] = 4
        self.state.elapsed[0] = self.params["response_timeout"]
        self.state.reset([0])
        log = self.env.extras["log"]
        self.assertEqual(float(log["Metrics/wall/front_pair_clear_rate"]), 1.)
        self.assertEqual(float(log["Metrics/wall/hind_pair_clear_rate"]), 0.)
        self.assertEqual(float(log["Metrics/wall/response_timeout_rate"]), 1.)
        self.assertEqual(float(log["Metrics/wall/base_push_failure_rate"]), 0.)
        self.state.reset([1])
        self.assertEqual(float(log["Metrics/wall/base_push_failure_rate"]), 1.)

    def test_clean_landing_gets_recovery_only_while_fully_clear(self):
        self.step()
        data = self.env.scene["robot"].data
        data.root_pos_w[:, 0] = 1.5
        data.body_pos_w[:, :, 0] = 1.2
        self.step()
        self.assertFalse(bool(self.state.triggered[0]))
        self.assertGreater(float(self.state.values["recovery"][0]), 0.)
        data.body_pos_w[:, 3, 0] = .95
        self.step()
        self.assertEqual(float(self.state.values["recovery"][0]), 0.)

    def test_supported_wall_sequence_requires_order_and_load(self):
        data = self.env.scene["robot"].data
        feet = data.body_pos_w
        self.env.scene.sensors["contact_forces"].data.current_contact_time[:] = .1
        data.projected_gravity_b[:, 0] = -.2
        feet[:, :2, 0] = 1.
        feet[:, :2, 2] = .3765
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.climb_step), [0, 0])
        self.env.scene.sensors["FL"].data.force_matrix_w[0, 0, 0, 2] = 12.
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["front_top"]) * self.env.step_dt, [1., 0.])
        self.assertEqual(int(self.state.climb_step[0]), 0)
        self.step()
        self.assertEqual(float(self.state.values["front_top"][0]), 0.)
        self.env.scene.sensors["FR"].data.force_matrix_w[0, 0, 0, 2] = 12.
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.climb_step), [1, 0])
        data.root_pos_w[:, 0] = 1.
        data.root_pos_w[:, 2] = .45
        feet[:, :2, 0] = 1.05
        self.step()
        feet[:, :2, 0] = 1.2
        feet[:, :2, 2] = .08
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.climb_step), [2, 2])
        data.root_pos_w[:, 0] = 1.5
        feet[:, 2, 0] = 1.05
        feet[:, 2, 2] = .3765
        self.step()
        feet[:, 2, 0] = 1.2
        feet[:, 2, 2] = .08
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.climb_step), [3, 3])
        feet[:, 3, 0] = 1.05
        feet[:, 3, 2] = .3765
        self.step()
        feet[:, 3, 0] = 1.2
        feet[:, 3, 2] = .08
        self.step()
        np.testing.assert_array_equal(np.asarray(self.state.climb_step), [4, 4])
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["sequence"]), 0.)
        self.state.reset([0])
        self.assertEqual(int(self.state.climb_step[0]), 0)

    def test_stall_grace_oscillation_and_partial_reset(self):
        for _ in range(45):
            self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["stall"]), [0., 0.])
        for step in range(65):
            self.env.scene["robot"].data.root_pos_w[:, 0] = .70 + .01 * (step % 2)
            self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["stall"]), [1., 1.])
        self.env.scene["robot"].data.root_pos_w[0, 0] += .05
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["stall"]), [0., 1.])
        self.state.reset([1])
        self.step()
        np.testing.assert_allclose(np.asarray(self.state.values["stall"]), [0., 0.])

    def test_contact_force_filter_missing_fails_loudly(self):
        sensor = SimpleNamespace(data=SimpleNamespace(force_matrix_w=None))
        with self.assertRaises(RuntimeError):
            self.ns["filtered_force"](sensor)

    def test_normal_tangent_slip_on_ground_and_vertical_wall(self):
        pos = torch.zeros(1,2,3)
        normal = torch.tensor([[[0.,0.,1.],[-1.,0.,0.]]])
        omega = torch.tensor([[[0.,10.,0.],[0.,10.,0.]]])
        vel = torch.tensor([[[.8,0.,0.],[0.,0.,.8]]])
        result = self.ns["contact_tangent_velocity"](vel, omega, pos, pos, normal, .08)
        np.testing.assert_allclose(np.asarray(result),np.zeros((1,2,3)),atol=1e-6)

    def test_base_pushing_fails_after_budget_not_first_touch(self):
        self.env.scene.sensors["base"].data.force_matrix_w[:,0,0,0] = -10.
        self.step()
        self.assertEqual(int(self.state.stage[0]),1)
        for _ in range(27):self.step()
        self.assertEqual(int(self.state.stage[0]),4)

    def test_one_update_per_step_and_clearance_without_height_not_crossing(self):
        self.env.scene.sensors["FL"].data.force_matrix_w[:,0,0,0] = -10.
        self.step()
        before = np.asarray(self.state.elapsed).copy()
        self.state.evaluate(self.env)
        np.testing.assert_array_equal(np.asarray(self.state.elapsed),np.asarray(before))
        self.env.scene["robot"].data.body_pos_w[:,:2,0] = 1.2
        self.step()
        self.assertEqual(int(self.state.stage[0]),1)
        np.testing.assert_array_equal(np.asarray(self.state.values["clear"]),[0.,0.])


if __name__=='__main__': unittest.main()
