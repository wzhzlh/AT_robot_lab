# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Dedicated mixed-curriculum HIM training launcher for dog_w1.

Combines flat, slope, sand(long_bars), stairs, tires, and wall in one unified
curriculum task (`RobotLab-Isaac-Velocity-Mixed-ATDog-DogW1-v0`).
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def _build_forwarded_argv(argv: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--agent", type=str, default=None)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--him_init_checkpoint", type=str, default=None)
    parser.add_argument("--flat_checkpoint", type=str, default=None)
    known, rest = parser.parse_known_args(argv)

    forwarded = [str(Path(__file__).with_name("train.py"))]
    forwarded.extend(["--task", known.task or "RobotLab-Isaac-Velocity-Mixed-ATDog-DogW1-v0"])
    forwarded.extend(["--agent", known.agent or "rsl_rl_him_cfg_entry_point"])
    if known.num_envs is not None:
        forwarded.extend(["--num_envs", str(known.num_envs)])

    init_ckpt = known.him_init_checkpoint or known.flat_checkpoint
    if init_ckpt:
        forwarded.extend(["--him_init_checkpoint", init_ckpt])
        if "--him_allow_observation_migration" not in rest:
            forwarded.append("--him_allow_observation_migration")

    forwarded.extend(rest)
    return forwarded


def main():
    if "-h" in sys.argv or "--help" in sys.argv:
        print(
            "Dedicated dog_w1 mixed-curriculum HIM training script.\n"
            "Defaults to --task RobotLab-Isaac-Velocity-Mixed-ATDog-DogW1-v0 "
            "--agent rsl_rl_him_cfg_entry_point.\n"
            "Optional: --flat_checkpoint <path> to warm-start from a converged Flat HIM model.\n"
            "All other flags are forwarded directly to train.py."
        )
    sys.argv = _build_forwarded_argv(sys.argv[1:])
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
