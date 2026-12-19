# DogW1 平地与上台阶联合训练

在 Isaac Lab 容器的项目根目录执行。运行时使用 HIM 六帧本体历史，策略输入 354 维，输出 12 个腿关节位置目标和 4 个轮速目标。地形射线用于训练奖励和统计，动作网络没有前视雷达输入。

## 混合训练

地形生成器共 20 列，其中 13 列为上台阶，7 列为平地。环境数选 20 的倍数以精确保持 65% 和 35%。台阶宽 30 cm，高度按 8 级课程在 4 到 13 cm 之间采样。初始等级覆盖 0 到 7。平地组按回合随机选择纵向滚动、横移、转向或停车，概率分别为 50%、20%、20%、10%。上阶速度为 0.58 到 0.68 m/s，单回合 8 秒，最后一个轮心越过顶端平台边缘 8 cm 后给出停车指令。

以下命令从旧课程模型初始化，重新开始优化器和迭代计数。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task RobotLab-Isaac-Velocity-Stairs-ATDog-DogW1-v0 --headless --num_envs 800 --seed 42 --max_iterations 50 --run_name summit_v2 --him_init_checkpoint logs/rsl_rl/atdog_dog_w1_stairs_him/2026-12-14_13-52-35/model_2000.pt
```

## 独立复测

训练日志中的 stair_success 用于课程升降级，要求有效上阶回合向前至少 3.25 m、支撑面正向升高至少 20 cm、四轮均已越过平台边缘 8 cm 且没有失败终止。复测额外检查四轮均越过最后一级、至少三轮同时接触、机身直立并连续保持 0.2 s。计入登顶的机器人还需存活至统计结束。平地误差跳过首秒，按有效控制帧统计。

```bash
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stairs_sim.py --headless --num_envs 200 --seed 137 --step_height 0.13 --checkpoint logs/rsl_rl/atdog_dog_w1_stairs_him/2026-12-14_13-52-35/model_2000.pt --checkpoint logs/rsl_rl/atdog_dog_w1_stairs_him/2026-12-17_15-22-37_summit_v2/model_50.pt
```

将单级高度改为 `--step_height 0.08` 可复测 8 cm 台阶。每个检查点都会单独重置环境和随机种子。

## 本次闭环对照

随机种子 137，每组 130 个台阶环境和 70 个平地环境。测试回合均为 8 秒，全部使用最后一轮越过平台边缘后停车的指令逻辑。

| 检查点 | 8 cm 四轮登顶 | 13 cm 四轮登顶 |
|---|---:|---:|
| 旧模型 2026-12-14_13-52-35/model_2000.pt | 115/130 | 117/130 |
| 第一轮 2026-12-17_15-16-09_mixed_ascent/model_100.pt | 121/130 | 103/130 |
| 第二轮 2026-12-17_15-22-37_summit_v2/model_50.pt | 118/130 | 112/130 |

第二轮在两种测试中的平地组均无提前终止。13 cm 场景中，第二轮的平地前进和后退平均轮接触占比分别为 99.27% 和 99.96%。横移方向速度平均绝对误差为 0.111 m/s，转向角速度平均绝对误差为 0.173 rad/s。13 cm 登顶优先时保留旧模型。第一轮在 6.5 秒的旧停车条件下训练，第二轮按本文配置训练，两轮均从旧模型独立初始化。单个随机种子的结果不能代表所有台阶和实机表现。
