"""Wall success, no-bypass, dwell, one-shot reward and reset checks."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from test_dog_w1_gait import torch, Manager, Scene

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1"


class WallTest(unittest.TestCase):
    def setUp(self):
        ns = {"torch": torch, "ManagerTermBase": Manager}
        tree = ast.parse((TASK / 'wall_rewards.py').read_text())
        tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        exec(compile(tree, 'wall_rewards.py', 'exec'), ns)
        self.ns = ns
        self.data = SimpleNamespace(root_pos_w=torch.tensor([[1.5, 0., .35], [1.5, 0., .35]]),
            body_pos_w=torch.tensor([[[1.3, .22, .08]]*4, [[1.3, .22, .08]]*4]),
            projected_gravity_b=torch.tensor([[0., 0., -1.], [0., 0., -1.]]), root_ang_vel_b=torch.zeros(2,3), root_lin_vel_b=torch.zeros(2,3))
        scene = Scene(robot=SimpleNamespace(data=self.data));scene.env_origins=torch.zeros(2,3)
        self.env = SimpleNamespace(scene=scene, num_envs=2, device='cpu', common_step_counter=0, step_dt=.02)
        response = SimpleNamespace(values={"swing_eligible": torch.tensor([[True]*4, [False]*4])}, evaluate=lambda env: None, climb_step=torch.tensor([4, 4]), all_ground=torch.tensor([True, True]))
        self.env.reward_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=response))
        params = dict(asset_cfg=SimpleNamespace(body_ids=[0,1,2,3]), wall_x=1., wall_thickness=.08, wall_length=1.8,
            progress_scale=3., success_bonus=10., progress_limit=.6, base_margin=.35,
            foot_margin=.08, lane_margin=.3, upright_threshold=.94, max_angular_speed=.6,
            max_linear_speed=.8, min_base_height=.22, max_base_height=.55,
            max_foot_height=.18, stable_duration=.3, departure_distance=.18)
        self.wall_episode = torch.tensor([True, True])
        self.env.command_manager = SimpleNamespace(get_term=lambda _: SimpleNamespace(wall_episode=self.wall_episode))
        self.env.extras = {"log": {}}
        self.params=params;self.reward=ns['WallTraversalReward'](SimpleNamespace(params=params),self.env)

        self.reward._env = self.env

    def test_wall_geometry_reads_randomized_pose(self):
        self.env.scene["WallFront"] = SimpleNamespace(data=SimpleNamespace(
            root_pos_w=torch.tensor([[2.09, 0., .14], [1.99, 0., .12]])))
        self.env.cfg = SimpleNamespace(wall_height=.26)
        wall_x, wall_top = self.ns["wall_geometry"](self.env)
        np.testing.assert_allclose(np.asarray(wall_x), [2.09, 1.99])
        np.testing.assert_allclose(np.asarray(wall_top), [.27, .25])
        self.reward.evaluate(self.env)
        self.assertEqual(tuple(self.reward.progress.shape), (2,))
        self.reward(env=self.env, **dict(self.params, wall_height=.26))

    def test_all_feet_and_lane_and_stable_landing_required(self):
        f=self.ns['crossing_conditions'];args=(1., .08, .9, .35, .08, .3, .94, .6, .22, .55, .18)
        result=f(self.data.root_pos_w,self.data.body_pos_w,self.data.projected_gravity_b[:,2],
                 torch.zeros(2),*args)
        np.testing.assert_array_equal(np.asarray(result),[True,True])
        self.data.body_pos_w[0,3,0]=.9
        self.data.root_pos_w[1,1]=1.
        result=f(self.data.root_pos_w,self.data.body_pos_w,self.data.projected_gravity_b[:,2],torch.zeros(2),*args)
        np.testing.assert_array_equal(np.asarray(result),[False,False])

    def test_success_dwell_one_shot_and_partial_reset(self):
        for step in range(16):
            self.env.common_step_counter=step
            self.reward.evaluate(self.env)
        self.assertFalse(bool(self.reward.success[0]))
        self.data.root_pos_w[:, 0] += .20
        self.data.root_lin_vel_b[:, 0] = .2
        self.env.common_step_counter += 1
        self.reward.evaluate(self.env)
        self.assertTrue(bool(self.reward.success[0]))
        self.env.common_step_counter+=1
        value=self.reward(self.env,**self.params)
        np.testing.assert_allclose(np.asarray(value),[0.,0.])
        self.reward.reset([0])
        self.assertFalse(bool(self.reward.success[0]))
        self.assertTrue(bool(self.reward.success[1]))

    def test_stability_timer_requires_continuous_landing(self):
        for _ in range(6):
            self.env.common_step_counter += 1
            self.reward.evaluate(self.env)
        self.data.root_ang_vel_b[:, 0] = torch.tensor([.59, .61])
        self.env.common_step_counter += 1
        self.reward.evaluate(self.env)
        np.testing.assert_allclose(np.asarray(self.reward.stable_time), [.14, 0.], atol=1e-6)
        self.assertFalse(bool(self.reward.landed.any()))

    def test_landing_and_departure_high_water_marks(self):
        stability = departure = 0.
        def step():
            nonlocal stability, departure
            self.env.common_step_counter += 1
            self.reward.evaluate(self.env)
            stability += 4 * float(self.reward.stability_gain[0])
            departure += 6 * float(self.reward.departure_gain[0])
        for _ in range(6):
            step()
        self.data.root_ang_vel_b[:, 0] = 1.
        step()
        self.data.root_ang_vel_b[0, 0] = 0.
        for _ in range(30):
            step()
        self.assertAlmostEqual(stability, 4.)
        for offset in (.09, .03, .09):
            self.data.root_pos_w[0, 0] = 1.5 + offset
            step()
        self.assertAlmostEqual(departure, 3., places=5)
        self.data.root_pos_w[0, 0] = 1.70
        self.data.root_lin_vel_b[0, 0] = .2
        step()
        step()
        self.assertAlmostEqual(departure, 6.)
        self.reward.reset([0, 1])
        log = self.env.extras["log"]
        np.testing.assert_array_equal(np.asarray(log["Metrics/wall/stable_given_cleared"]), [1., 0.])
        np.testing.assert_array_equal(np.asarray(log["Metrics/wall/departed_given_stable"]), [1.])

    def test_wall_clearance_only_applies_near_obstacle_and_uses_local_origin(self):
        reward = self.ns["wall_clearance_error"]
        self.data.body_pos_w[0, :, 0] = 1.
        self.data.body_pos_w[0, :, 2] = .0765
        cfg = self.params["asset_cfg"]
        result = reward(self.env, cfg, 1., .08, .3, .0765, .12, .03)
        np.testing.assert_allclose(np.asarray(result), [.33**2, 0.])
        self.env.scene.env_origins[:, 0] = 10.
        self.data.root_pos_w[:, 0] += 10.
        self.data.body_pos_w[:, :, 0] += 10.
        translated = reward(self.env, cfg, 1., .08, .3, .0765, .12, .03)
        np.testing.assert_allclose(np.asarray(translated), np.asarray(result))

    def test_progress_does_not_reward_back_and_forth(self):
        self.data.root_pos_w[:,0]=.5
        first=self.reward(self.env,**self.params)
        self.assertGreater(float(first[0]),0.)
        for step,x in [(1,.2),(2,.5)]:
            self.env.common_step_counter=step;self.data.root_pos_w[:,0]=x
            np.testing.assert_allclose(np.asarray(self.reward(self.env,**self.params)),[0.,0.])

    def test_wall_recipe_is_complete_and_parameters_are_local(self):
        from test_dog_w1_gait import load_namespace, PARAMS
        from test_dog_w1_wall_response import response_namespace
        tree = ast.parse((TASK / "wall_env_cfg.py").read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        names = {n.attr for function in functions for n in ast.walk(function)
                 if isinstance(n, ast.Attribute) and ast.unparse(n.value) in ("cfg.rewards", "rewards")}
        rewards = SimpleNamespace(**{name: SimpleNamespace(weight=0., params={
            "asset_cfg": SimpleNamespace(), "sensor_cfg": SimpleNamespace(),
        }) for name in names})
        cfg = SimpleNamespace(rewards=rewards, leg_joint_names=["legs"], wheel_joint_names=["wheels"],
                              base_link_name="base", foot_link_name=".*_foot",
                              wall_speed_soft_margin=.10, wall_speed_failure_margin=.35,
                              wall_x=1., wall_height=.3, wall_thickness=.08, wall_length=1.8, wall_base_margin=.3, wall_wheel_radius=.0865,
                              observations=SimpleNamespace(policy=SimpleNamespace(phase=SimpleNamespace(params=PARAMS))))
        ns = {**load_namespace(), "COMMAND_PARAMS": {k: PARAMS[k] for k in ("command_name", "translation_threshold", "yaw_threshold")}, **self.ns, **response_namespace(), "RewTerm": SimpleNamespace,
              "SceneEntityCfg": lambda name, **kw: SimpleNamespace(name=name, **kw)}
        exec(compile(ast.Module(body=functions, type_ignores=[]), "wall_env_cfg.py", "exec"), ns)
        ns["wall_configure_rewards"](cfg)
        self.assertLess(rewards.base_height_l2.weight, 0.)
        self.assertTrue(rewards.feet_contact.params["wall_contact_gait"])
        self.assertEqual(rewards.feet_slide.weight, 0.)
        self.assertIs(rewards.feet_contact.func, ns["wheel_step_contact"])
        self.assertNotIn("phase_offset", rewards.feet_contact.params)
        self.assertEqual(rewards.track_lin_vel_xy_exp.weight, 35.)
        self.assertEqual(rewards.wall_stop_after_clear.weight, 5.)
        self.assertEqual(rewards.wall_departure_progress.weight, 6.)
        self.assertEqual(rewards.feet_contact.weight, 3.)
        lift_terms = [term for term in vars(rewards).values() if getattr(term, "params", {}).get("component") == "lift_progress"]
        self.assertEqual(len(lift_terms), 1)
        self.assertGreater(rewards.wall_response_clear.weight, lift_terms[0].weight)
        self.assertEqual(rewards.wall_task.params["success_bonus"], 20.)
        self.assertEqual(rewards.wall_task.params["stable_duration"], .13)
        # All computation signatures must accept exactly the locally configured parameters.
        for name in ("wall_task", "wall_foot_clearance", "wall_base_clearance"):
            import inspect
            term = getattr(rewards, name)
            inspect.signature(term.func.__call__ if isinstance(term.func, type) else term.func).bind(
                *([None, self.env] if isinstance(term.func, type) else [self.env]), **term.params)
        source = (TASK / "wall_env_cfg.py").read_text()
        self.assertNotIn("flat_configure_rewards", source)
        self.assertIn("self.rewards = ATDogDogW1RewardsCfg()", source)

    def test_wall_distance_only_affects_reward(self):
        class Command:
            def _update_command(self):
                pass

        ns = {"DogW1VelocityCommand": Command, "torch": torch}
        tree = ast.parse((TASK / "commands.py").read_text())
        tree.body = [n for n in tree.body if getattr(n, "name", None) == "DogW1WallVelocityCommand"]
        exec(compile(tree, "commands.py", "exec"), ns)
        cls = ns["DogW1WallVelocityCommand"]
        cmd = cls.__new__(cls)
        cmd.pending_wall_pose = None
        cmd.wall_episode = self.wall_episode
        cmd.feet = [0, 1, 2, 3]
        cmd.robot = self.env.scene["robot"]
        cmd._env = self.env
        self.env.cfg = SimpleNamespace(wall_x=1.04, wall_thickness=.08, wall_wheel_radius=.08,
                                       wall_braking_distance=.4)
        cmd.vel_command_b = torch.tensor([[.16, 0., 0.], [.24, 0., 0.]])
        for front, hind, expected in [(.4, .0, 0.), (.72, .2, .75), (1.3, .8, 1.), (2., 1.6, 1.)]:
            self.data.body_pos_w[:, :2, 0] = front
            self.data.body_pos_w[:, 2:, 0] = hind
            cmd._update_command()
            np.testing.assert_allclose(np.asarray(cmd.vel_command_b[:, 0]), [.16, .24], atol=1e-6)
            np.testing.assert_allclose(np.asarray(cmd.climb_fraction), expected, atol=1e-6)

    def test_wall_speed_limits_and_simultaneous_success(self):
        cmd = SimpleNamespace(wall_episode=self.wall_episode, command=torch.zeros(2, 3))
        self.env.command_manager = SimpleNamespace(get_term=lambda _: cmd)
        cmd.command[:, 0] = .30
        excess = self.ns["wall_forward_speed_excess"]
        failed = self.ns["wall_overspeed"]
        self.data.root_lin_vel_b[:, 0] = torch.tensor([2.90, .48])
        np.testing.assert_allclose(np.asarray(excess(self.env, "base_velocity", .10)), [2.50, .08], atol=1e-6)
        np.testing.assert_array_equal(np.asarray(failed(self.env, "base_velocity", .35)), [True, False])
        self.wall_episode[0] = False
        self.assertFalse(bool(failed(self.env, "base_velocity", .35).any()))
        self.wall_episode[0] = True
        self.reward.params["overspeed_margin"] = .35
        self.reward.landed[:] = True
        self.data.root_lin_vel_b[:, 0] = torch.tensor([.70, .31])
        self.reward.evaluate(self.env)
        np.testing.assert_array_equal(np.asarray(self.reward.success), [False, True])
        np.testing.assert_array_equal(np.asarray(self.reward.bonus), [0., 1.])

    def test_speed_reward_and_terminal_event_units(self):
        cmd = SimpleNamespace(wall_episode=self.wall_episode, command=torch.tensor([[.4, 0., 0.], [.16, 0., 0.]]),
                              climb_fraction=torch.tensor([0., 1.]))
        self.env.command_manager = SimpleNamespace(get_term=lambda name: cmd)
        if isinstance(torch, SimpleNamespace):
            torch.exp = np.exp
        tracking = self.ns["wall_velocity_tracking"]
        np.testing.assert_allclose(np.asarray(tracking(self.env, "base_velocity", .15)), [0., 0.])
        self.data.root_lin_vel_b[:, 0] = cmd.command[:, 0]
        np.testing.assert_allclose(np.asarray(tracking(self.env, "base_velocity", .15)), [1., .7], atol=1e-6)
        self.env.termination_manager = SimpleNamespace(get_term=lambda name: torch.tensor([False, name == "wall_out_of_lane"]))
        np.testing.assert_allclose(np.asarray(self.ns["wall_failure"](self.env) * -2 * self.env.step_dt), [0., -2.])

    def test_registration_all_wall_runners_exist(self):
        src=(TASK/'__init__.py').read_text()
        for stage in ['Wall']:
            self.assertIn(f'RobotLab-Isaac-Velocity-{stage}-ATDog-DogW1-v0',src)
            for module,suffix in [('rsl_rl_him_cfg','HIMRunnerCfg'),('rsl_rl_ppo_cfg','PPORunnerCfg'),('cusrl_ppo_cfg','TrainerCfg')]:
                self.assertIn(f'class ATDogDogW1{stage}{suffix}',(TASK/'agents'/f'{module}.py').read_text())


if __name__=='__main__':unittest.main()
