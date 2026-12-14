"""Verification tests for dog_w1 mixed-curriculum training setup."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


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
        self.assertEqual(
            critic_terms[:10],
            [
                "base_lin_vel",
                "base_ang_vel",
                "projected_gravity",
                "velocity_commands",
                "joint_pos",
                "joint_vel",
                "actions",
                "phase",
                "height_scan",
                "wheel_contact_forces",
            ],
        )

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
                "mixed_wheel_contact_forces",
                "terrain_levels_mixed",
            }.issubset(fn_names)
        )


if __name__ == "__main__":
    unittest.main()
