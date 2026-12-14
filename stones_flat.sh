#!/usr/bin/env bash
# 在 Isaac Lab 容器内运行，两个阶段使用相同的地图观测网络。
set -euo pipefail
cd "$(dirname "$0")"
train=(/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --headless --num_envs 256)
flat_runs=logs/rsl_rl/atdog_dog_w1_stones_flat_teacher
latest_model() {
    find "$1" -maxdepth 1 -type f -name 'model_*.pt' | sort -V | tail -1
}
case "${1:-flat}" in
    flat)
        checkpoint=${2:-$(latest_model logs/rsl_rl/atdog_dog_w1_flat_him/Flat)}
        iterations=${3:-1000}
        [[ -f "$checkpoint" ]] || { echo "找不到 Flat 初始模型" >&2; exit 1; }
        exec "${train[@]}" --task RobotLab-Isaac-Velocity-StonesFlat-ATDog-DogW1-v0 \
            --him_init_checkpoint "$checkpoint" --max_iterations "$iterations" --run_name from_flat
        ;;
    teacher)
        if [[ $# -ge 2 ]]; then
            checkpoint=$2
        else
            checkpoint=$(find "$flat_runs" -mindepth 2 -maxdepth 2 -type f -name 'model_*.pt' | sort -V | tail -1)
        fi
        [[ -f "$checkpoint" ]] || { echo "找不到 stones_flat 模型" >&2; exit 1; }
        exec "${train[@]}" --task RobotLab-Isaac-Velocity-Stones-ATDog-DogW1-v0 \
            --him_init_checkpoint "$checkpoint" --max_iterations "${3:-20000}" --run_name from_stones_flat
        ;;
    *) echo "用法：bash stones_flat.sh flat [Flat检查点] [训练轮数] | teacher [stones_flat检查点] [训练轮数]" >&2; exit 2 ;;
esac
