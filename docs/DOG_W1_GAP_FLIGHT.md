# Dog W1 沟壑直接动作蒸馏

## 当前统一学生

教师使用已训练的 flight01 关节策略。它从特权局部地形图判断沟沿，用交叉熵法（CEM）优化的分段关节目标和机身姿态反馈生成 12 个腿部位置目标和 4 个轮速目标。师生均不规划足端落点，不做足端逆运动学。

学生在 50 Hz 下读取六帧本体历史 `[N,354]` 和倒置 MID-360 相对高程、有效掩码 `[N,2,48,48]`。模型内保留冻结的原 Flat HIM，雷达分类器和历史反馈网络选择关节动作分支。用完整的 16 维教师示范拟合跳跃分支，教师阶段仅用作训练监督。推理不输入场景组别、位置真值或教师时钟。部署时按 50 Hz 回填实际发出的上一拍归一化动作，重置时清空历史。

未识别沟壑时沿用平地策略，包括前进、后退、横移、转向和停车。近端盲区前没有支撑证据时不启动助跑，起跳还须看见对岸。起跳后允许在雷达暂时看不到沟时继续腾空与缓冲，随后根据六帧本体状态恢复平地策略。空栅格回退平地不能保证未知地形安全，部署端仍需检查传感器时效。当前验证范围是宽 0.36 m、深 0.40 m 的直线沟壑，沟壑组前进指令 1.0 至 1.5 m/s。

## 复现训练

在 Isaac Lab 容器的项目根目录运行。第一步使用已训练的教师采集演示。每批 208 个沟壑环境和 112 个平地环境，平地使用拼接平台。蒸馏每批 260 个沟壑样本和 140 个平地样本。旧版 `--distill` 仅训练起跳分类器，新版使用下列两个入口。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py --headless --collect_direct --resume logs/rsl_rl/atdog_dog_w1_gap_teacher/flight01/epoch_11.pt --out logs/rsl_rl/atdog_dog_w1_gap_student/direct_repro --num_envs 320 --epochs 2 --seed 47
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/distill_gap_direct.py --samples logs/rsl_rl/atdog_dog_w1_gap_student/direct_repro --out logs/rsl_rl/atdog_dog_w1_gap_student/direct_repro/model --steps 3000 --seed 43
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/export_stones_student.py --checkpoint logs/rsl_rl/atdog_dog_w1_gap_student/direct_repro/model/student_3000.pt
```

## v7 复测

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py --student logs/rsl_rl/atdog_dog_w1_gap_student/direct01/v7/student_3000.pt --out logs/rsl_rl/atdog_dog_w1_gap_student/direct01/v7/play --num_envs 1 --seed 42
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py --headless --student logs/rsl_rl/atdog_dog_w1_gap_student/direct01/v7/student_3000.pt --out logs/rsl_rl/atdog_dog_w1_gap_student/direct01/v7/eval137 --num_envs 320 --seed 137 --trace_flat
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py --headless --student logs/rsl_rl/atdog_dog_w1_gap_student/direct01/v7/student_3000.pt --out logs/rsl_rl/atdog_dog_w1_gap_student/direct01/v7/rc --num_envs 160 --seed 42 --check_recovery
```

| 种子 | 落稳 | 严格跳跃 | 平地动作偏离步数 |
|---|---:|---:|---:|
| 42 | 154/208 | 141/208 | 0/16634 |
| 137 | 150/208 | 138/208 | 0/17732 |

两组四轮共同腾空中位数均为 0.145 s，最低轮峰值净空中位数 0.108 m。平地由统一学生执行，原 Flat HIM 只用于比较同一观测下的 16 维动作，任一维绝对差超过 0.001 计作偏离。本次两组最大差均为零。单环境播放只测沟壑。

恢复专项测试延迟回合重置，104 个沟壑回合中 71 个落稳，71 个均在姿态直立时连续至少 5 步输出与平地基线一致的动作。v4 在两组常规测试中落稳 344/416，但恢复专项只有 1/84 落稳回合恢复原动作。优先选用可恢复的 v7。本结果没有验证任意沟宽、长期行走、MuJoCo 或实机。

---

## 旧版跳沟训练 flight01

训练沟宽 0.36 m、深 0.40 m。使用 Flat HIM 主干和 jump02 的第 41 轮跳跃参数初始化，保留八段动作的固定步长。教师根据特权局部图检测沟沿，以交叉熵法（CEM）优化前后腿左右对称的目标角、轮速及姿态反馈。学生复制动作和反馈参数，以 48×48 高程和有效掩码学习起跳分类，依据最近六帧轮速动作恢复阶段。每次进入技能应清空动作历史。

训练批次按 65% 沟壑、35% 平地划分。平地将两平台拼接，由冻结的 Flat HIM 接管，并提供不起跳的负样本。教师动作搜索只在沟壑上评分。平地与跳跃通过外部选策切换，跳跃模型不支持停车。单环境播放仅测试沟壑。

## 训练与复测

在容器仓库根目录执行。复现输出另存到 flight_repro，保留 flight01。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py \
  --headless --num_envs 640 --seed 43 --epochs 12 \
  --resume logs/rsl_rl/atdog_dog_w1_gap_teacher/jump02/epoch_41.pt \
  --out logs/rsl_rl/atdog_dog_w1_gap_teacher/flight_repro

/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py \
  --headless --num_envs 320 --seed 47 --epochs 2 --distill \
  --resume logs/rsl_rl/atdog_dog_w1_gap_teacher/flight_repro/epoch_11.pt \
  --out logs/rsl_rl/atdog_dog_w1_gap_student/flight_repro

/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py \
  --num_envs 1 --seed 42 \
  --student logs/rsl_rl/atdog_dog_w1_gap_student/flight01/student_1500.pt \
  --out logs/rsl_rl/atdog_dog_w1_gap_student/flight01/play
```

## Isaac Sim 学生首回合结果

| 种子 | 沟壑环境 | 腾空后落稳 | 严格跳跃 | 四轮共同腾空时间中位数 | 最低轮峰值净空中位数 |
|---|---:|---:|---:|---:|---:|
| 42 | 208 | 181 | 156 | 145 ms | 10.4 cm |
| 137 | 208 | 184 | 165 | 145 ms | 10.5 cm |

落稳需在机身经过沟上方时检测到至少 40 ms 的四轮共同离地，并在对岸连续 100 ms 四轮着地、姿态稳定。严格跳跃额外要求经过沟上方时四轮共同离地计时达到 80 ms，且最低轮相对平台的净空峰值达到 4 cm。两个峰值可来自不同时刻，不代表整个沟宽全程无接触。未做 MuJoCo 或实机验证。

## flight02 教师动作与时序联合优化

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py \
  --headless --num_envs 640 --seed 53 --epochs 40 --tune_timing \
  --resume logs/rsl_rl/atdog_dog_w1_gap_teacher/flight01/epoch_11.pt \
  --out logs/rsl_rl/atdog_dog_w1_gap_teacher/flight02
```

时序搜索从六个过渡阶段的 5、4、4、4、4、5 步开始。每个候选最多改变一个阶段一步，每步 20 ms，单段限制 3–6 步，便于学生用六帧动作历史恢复。复测得分结合落稳、严格跳跃、腾空时间、轮端净空和触地时姿态及前一帧下降速度。每轮保留 48 个沟壑环境复测均值，剩下 368 个沟壑环境按每组 8 个评估候选，224 个平地环境运行冻结的 Flat HIM。日志中的复测得分用于选取 best.pt，需另用不同种子评估后再蒸馏。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_gap_jump.py \
  --headless --num_envs 640 --seed 137 --evaluate \
  --resume logs/rsl_rl/atdog_dog_w1_gap_teacher/flight02/best.pt \
  --out logs/rsl_rl/atdog_dog_w1_gap_teacher/flight02/eval137
```
