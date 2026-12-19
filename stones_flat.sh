#!/usr/bin/env bash
# 在 Isaac Lab 容器中从指定 Flat 权重直接启动普通 Stones。
set -euo pipefail
cd "$(dirname "$0")"
exec /workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task RobotLab-Isaac-Velocity-Stones-ATDog-DogW1-v0 \
    --headless --num_envs 80 --max_iterations 50 \
    --him_init_checkpoint logs/rsl_rl/atdog_dog_w1_flat_him/Flat/model_7600.pt \
    --run_name stones_step7600
