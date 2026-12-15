"""Verification tests for dog_w1 mixed-curriculum training setup."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1"
LAUNCHER = ROOT / "scripts/reinforcement_learning/rsl_rl/train_dog_w1_mixed.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DogW1MixedCurriculumTest(unittest.TestCase):
    def test_launcher_forwards_task_agent_and_warm_start(self):
        launcher = _load_module("train_dog_w1_mixed", LAUNCHER)
        argv = launcher._build_forwarded_argv(
            ["--num_envs", "1024", "--flat_checkpoint", "/tmp/flat_model.pt", "--headless"]
        )
        self.assertTrue(argv[0].endswith("train.py"))
        self.assertIn("--task", argv)
        self.assertEqual(argv[argv.index("--task") + 1], "RobotLab-Isaac-Velocity-Mixed-ATDog-DogW1-v0")
        self.assertEqual(argv[argv.index("--agent") + 1], "rsl_rl_him_cfg_entry_point")
        self.assertEqual(argv[argv.index("--num_envs") + 1], "1024")
        self.assertEqual(argv[argv.index("--him_init_checkpoint") + 1], "/tmp/flat_model.pt")
        self.assertIn("--him_allow_observation_migration", argv)
        self.assertIn("--headless", argv)

    def test_registration_and_runner_exist(self):
        init_text = (TASK / "__init__.py").read_text()
        self.assertIn("RobotLab-Isaac-Velocity-Mixed-ATDog-DogW1-v0", init_text)
        self.assertIn("mixed_env_cfg:ATDogDogW1MixedEnvCfg", init_text)
        self.assertIn("rsl_rl_him_cfg:ATDogDogW1MixedHIMRunnerCfg", init_text)

        him_tree = ast.parse((TASK / "agents/rsl_rl_him_cfg.py").read_text())
        runner_cls = next(
            n for n in him_tree.body if isinstance(n, ast.ClassDef) and n.name == "ATDogDogW1MixedHIMRunnerCfg"
        )
        base_names = [ast.unparse(b) for b in runner_cls.bases]
        self.assertEqual(base_names, ["RslRlOnPolicyRunnerCfg"])

    def test_mixed_terrain_contains_all_six_curricula_and_sums_to_one(self):
        tree = ast.parse((TASK / "mixed_terrain.py").read_text())
        cfg_assign = next(
            n
            for n in tree.body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id == "DOG_W1_MIXED_TERRAIN_CFG"
        )
        sub_kw = next(kw for kw in cfg_assign.value.keywords if kw.arg == "sub_terrains")
        sub_dict = sub_kw.value
        keys = [ast.literal_eval(k) for k in sub_dict.keys]
        self.assertEqual(set(keys), {"flat", "slope", "sand", "stairs", "tires", "wall"})
        proportions = []
        for val in sub_dict.values:
            prop_kw = next(kw for kw in val.keywords if kw.arg == "proportion")
            proportions.append(ast.literal_eval(prop_kw.value))
        self.assertAlmostEqual(sum(proportions), 1.0, places=6)
        self.assertEqual(dict(zip(keys, proportions)), dict(
            flat=.15, slope=.10, sand=.10, stairs=.25, tires=.20, wall=.20,
        ))

    def test_mixed_policy_and_critic_layout(self):
        tree = ast.parse((TASK / "mixed_env_cfg.py").read_text())
        policy_cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ATDogDogW1MixedPolicyCfg"
        )
        critic_cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ATDogDogW1MixedCriticCfg"
        )
        policy_terms = [n.targets[0].id for n in policy_cls.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)]
        critic_terms = [n.targets[0].id for n in critic_cls.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)]
        self.assertEqual(
            policy_terms[:7],
            ["phase", "base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"],
        )
        self.assertNotIn("height_scan", critic_terms)
        self.assertNotIn("wheel_contact_forces", critic_terms)
        self.assertEqual(
            critic_terms[:8],
            [
                "base_lin_vel",
                "base_ang_vel",
                "projected_gravity",
                "velocity_commands",
                "joint_pos",
                "joint_vel",
                "actions",
                "phase",
            ],
        )

    def test_slope_step_and_signed_wheel_assist(self):
        try:
            import torch
        except ImportError:
            self.skipTest("请在 Isaac Lab 环境中运行张量测试")
        # 只导入纯张量函数，避免测试依赖仿真器启动。
        ns = {"torch": torch, "WHEEL_GROUND_SENSOR_ORDER": ("FR", "FL", "RR", "RL")}
        for filename, names in [
            ("phase_observations.py", {"moving_command"}),
            ("rewards.py", {"stepping_command"}),
            ("mixed_rewards.py", {"wheel_obstacle_relief", "mixed_obstacle_wheel_rolling", "mixed_targeted_leg_lift",
                                  "mixed_crossing_progress", "mixed_step_wheel_cost"}),
        ]:
            tree = ast.parse((TASK / filename).read_text())
            tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
            exec(compile(tree, filename, "exec"), ns)

        cmd = torch.tensor([[.6, 0, 0], [-.6, 0, 0], [.6, 0, 0], [0, .4, 0], [0, 0, .8], [.6, 0, 0]])
        speed = torch.tensor([.6, -.6, .6, .6, .6, .6])
        joints = speed[:, None] * torch.tensor([-1., 1., -1., 1.]) / .0765
        data = SimpleNamespace(joint_vel=joints, root_lin_vel_b=cmd.clone())
        data.root_lin_vel_b[2, 0] = 0.
        contact = torch.ones(6, 4)
        contact[5] = 0.
        sensors = {"contact": SimpleNamespace(data=SimpleNamespace(current_contact_time=contact))}
        for name in ns["WHEEL_GROUND_SENSOR_ORDER"]:
            hits = torch.zeros(6, 9, 4, 3)
            hits[..., 2] = torch.arange(9)[:, None] * .04 * .36
            if name == "FR":
                hits[:, 5:, :, 2] += .08
            sensors[name] = SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits.flatten(1, 2)))

        class Scene(dict):
            pass

        scene = Scene(robot=SimpleNamespace(data=data))
        scene.sensors = sensors
        scene.env_origins = torch.zeros(6, 3)
        env = SimpleNamespace(scene=scene, num_envs=6, common_step_counter=1,
                              command_manager=SimpleNamespace(get_command=lambda _: cmd))
        mask = ns["wheel_obstacle_relief"](env)[1]
        self.assertTrue(mask[:, 0].all() and not mask[:, 1:].any())
        score = ns["mixed_obstacle_wheel_rolling"](
            env, SimpleNamespace(name="robot"), SimpleNamespace(joint_ids=slice(None)),
            SimpleNamespace(name="contact", body_ids=slice(None)),
        )
        torch.testing.assert_close(score, torch.tensor([1., 1., 0., 0., 0., 0.]))
        wheels = SimpleNamespace(name="robot", joint_ids=slice(None))
        sensor = SimpleNamespace(name="contact", body_ids=slice(None))
        cost = ns["mixed_step_wheel_cost"](env, wheels)
        torch.testing.assert_close(cost, torch.tensor([0., 0., 0., .36, .36, 0.]))
        term = SimpleNamespace(start_heading=torch.zeros(6), best_distance=torch.zeros(6))
        env.command_manager.get_term = lambda _: term
        env.step_dt = .02
        data.root_pos_w = cmd.clone() * env.step_dt
        data.root_pos_w[2] = 0.
        progress = ns["mixed_crossing_progress"]
        torch.testing.assert_close(progress(env, sensor), score)
        data.root_pos_w *= .5
        torch.testing.assert_close(progress(env, sensor), torch.zeros(6))
        data.root_pos_w *= 2.
        torch.testing.assert_close(progress(env, sensor), torch.zeros(6))
        self.assertTrue((ns["mixed_obstacle_wheel_rolling"](
            env, wheels, wheels, sensor, on_obstacle=False) == 0).all())

        # 仅 FR 遇障。其余轮即使同时抬高也不应获得额外奖励。
        data.body_pos_w = torch.zeros(6, 4, 3)
        data.body_pos_w[..., 2] = .0765 + .08 + 8 * .04 * .36 + .025
        data.body_lin_vel_w = torch.zeros_like(data.body_pos_w)
        data.projected_gravity_b = torch.tensor([[0., 0., -1.]]).expand(6, 3)
        # 遇障轮离地时三轮正常驱动可得满分；非遇障轮离地则降分。
        contact[0, 0] = 0.
        contact[1, 1] = 0.
        contact[5, 1] = 1.
        assist = ns["mixed_obstacle_wheel_rolling"](env, wheels, wheels, sensor)
        torch.testing.assert_close(assist, torch.tensor([1., .75, 0., 0., 0., 0.]))
        contact[:5] = 1.
        contact[:5, 0] = 0.
        contact[5] = 1.
        data.body_pos_w[1:3, 0, 2] = .0765 + .05
        data.body_lin_vel_w[2, 0, 2] = .45

        def lift():
            return ns["mixed_targeted_leg_lift"](
                env, SimpleNamespace(name="robot", body_ids=slice(None)),
                SimpleNamespace(name="contact", body_ids=slice(None)),
            )

        score = lift()
        self.assertAlmostEqual(score[0].item(), 1., places=5)
        self.assertTrue(0 < score[1] < score[0])
        self.assertTrue(0 < score[2] <= .2)
        torch.testing.assert_close(score[3:], torch.zeros(3))
        # 受阻上抬可以有侧向接触，完全腾空或仅单轮支撑不奖励。
        contact[2, 0] = 1.
        self.assertGreater(lift()[2].item(), 0.)
        contact[2, 1:] = 0.
        self.assertEqual(lift()[2].item(), 0.)
        contact[2] = 0.
        self.assertEqual(lift()[2].item(), 0.)
        contact[2, 1:] = 1.
        data.body_lin_vel_w.zero_()
        data.body_pos_w[:, 1:, 2] = .0765
        self.assertEqual(lift()[2].item(), 0.)
        torch.testing.assert_close(lift()[:2], score[:2])

    def test_mixed_rewards_functions_defined(self):
        tree = ast.parse((TASK / "mixed_rewards.py").read_text())
        fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue(
            {
                "wheel_obstacle_relief",
                "mixed_standing_posture",
                "mixed_flat_wheel_support",
                "mixed_targeted_leg_lift",
                "mixed_obstacle_wheel_rolling",
                "terrain_levels_mixed",
            }.issubset(fn_names)
        )


if __name__ == "__main__":
    unittest.main()
