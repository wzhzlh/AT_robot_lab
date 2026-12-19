> 普通 Stones 的单步目标 PPO 训练见[当前训练说明](DOG_W1_STONES_LIDAR_PPO.md)。本页保留旧版训练和回放记录，旧模型使用 StonesLegacy。

# DogW1 梅花桩教师训练

Gym 任务名为 `RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0`，默认训练器为 HIM PPO。以下命令在项目的 Isaac Lab 容器内、仓库根目录执行。

## 无足端规划的关节动作蒸馏（unified02）

本节使用独立入口。旧版 train.py 和下文的历史流程保留原规划器，不能混用。新教师使用场景标签在已有平地 HIM 和 direct03 之间选择。direct03 的早期示范来自带规划器的旧教师。此次采集不生成足端计划、不做逆解或轮速前馈，仅按真实轮子接触记录踩桩。两个教师分支均冻结。

学生只输入双通道 48×48 雷达高程及有效掩码、708 维本体历史。前 354 维是原平地策略 50 Hz 的六帧历史，后 354 维是下节 direct03 的 200 Hz 六帧历史。两段各自从旧到新排列，每次重置清空。模型每秒输出 200 次归一化的 12 个腿关节位置和 4 个轮速目标。旧版单窗口部署接口无法直接加载。

学生迁移过桩特征层，清空 16 维输出层后用教师动作做最小二乘拟合。雷达卷积网络用动作误差和地形分类损失训练。采集环境和门控训练批次均按 65% 桩组、35% 平地分配，过桩专用动作头只拟合桩组。未识别出高低差、整图无效、前进速度不超过 0.05 m/s 或横移与转向任一指令绝对值达到 0.1 时使用原平地网络。空图回退不代表前方安全。过桩训练采用标准六桩和约 0.39 m/s 直行指令。

以下命令按采集、蒸馏、闭环测试、连续平地测试、导出顺序执行。示例重训使用新目录，避免覆盖已有模型。

```bash
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py --headless --student --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/direct03/student_8000.pt --collect_joint logs/rsl_rl/atdog_dog_w1_stones_student/unified03/demo.pt --num_envs 120 --seed 73

/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/distill_stones_unified.py --samples logs/rsl_rl/atdog_dog_w1_stones_student/unified03/demo.pt --output logs/rsl_rl/atdog_dog_w1_stones_student/unified03 --steps 1500 --seed 73

/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py --headless --student --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/unified03/student_1500.pt --num_envs 80 --seed 42 --check_inputs

/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py --headless --student --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/unified03/student_1500.pt --num_envs 80 --seed 42 --layout floor --max_steps 100

/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/export_stones_student.py --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/unified03/student_1500.pt
```

## 历史方案 direct03 的直接动作蒸馏（Behavior Cloning）

教师保留足端规划、逆运动学、载荷分配和策略残差。监督标签为实际发送给电机的 12 个位置目标和 4 个轮速目标，按原动作比例归一化。学生只运行双输入神经网络。不要附加 `--terrain_feedback` 或加载旧的支撑热图模型。

- 200 Hz 输入 6 帧历史，按从旧到新排列，形状为 [N,354]。每帧前两位补零，后续为角速度乘 0.25、投影重力、速度指令、12 个关节相对位置和 4 个零、16 个关节速度乘 0.05、上一拍归一化动作。每次重置时清空历史。
- 50 Hz 更新 [N,2,48,48] 雷达图，通道依次为相对高程和有效掩码。雷达扫描 10 Hz。网络不读取教师的足端计划、桩心、位置真值或时间进度。
- 默认模型内部使用关节位置直连和速度阻尼，忽略上拍动作字段。加 `--absolute` 可复现使用上拍动作、直接预测绝对目标的第一版。两版都直接返回 16 维归一化命令，外部无需再次叠加阻尼。速度请求各分量绝对值均不超过 0.05 时，输出全零。
- 采集与训练均为 65% 障碍、35% 平地。训练按环境留出验证集，联合镜像地图、本体状态与动作。当前教师演示使用原桩距和教师起点扰动，不覆盖任意桩距和缺桩。旧版采集文件缺少平地指令和重置标记，需要重新采集。

在 Isaac Lab 容器的仓库根目录依次运行。已有 direct01/data.pt 时可跳过采集，并将第二条命令的 --samples 改为该文件。下列命令使用新目录，保留已训练权重。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/collect_stones_feedback.py --headless --num_envs 400 --seed 43 --teacher logs/rsl_rl/atdog_dog_w1_stones_map_teacher/2026-12-16_06-52-37/model_700.pt --output logs/rsl_rl/atdog_dog_w1_stones_student/direct_base_repro/data.pt
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/distill_stones_direct.py --samples logs/rsl_rl/atdog_dog_w1_stones_student/direct_base_repro/data.pt --out logs/rsl_rl/atdog_dog_w1_stones_student/direct_base_repro --steps 12000 --seed 43
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py --headless --student --num_envs 80 --seed 42 --check_inputs --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/direct_base_repro/student_12000.pt
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/export_stones_student.py --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/direct_base_repro/student_12000.pt
```

### 当前部署版本 direct03

从 direct02 的 12000 步模型开始，以不同权重混合学生与教师的电机命令推进桩组仿真，在同一状态记录纯教师纠正目标。平地组保持教师控制。用混合数据继续训练 8000 步，学习率从 0.0003 退火到 0.0001。模型推理仍为 200 Hz 直接关节动作。下面的复现实验另存到 direct_mix_repro。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/collect_stones_feedback.py --headless --num_envs 400 --seed 73 --teacher logs/rsl_rl/atdog_dog_w1_stones_map_teacher/2026-12-16_06-52-37/model_700.pt --student logs/rsl_rl/atdog_dog_w1_stones_student/direct02/student_12000.pt --output logs/rsl_rl/atdog_dog_w1_stones_student/direct_mix_repro/mixed.pt
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/distill_stones_direct.py --samples logs/rsl_rl/atdog_dog_w1_stones_student/direct_mix_repro/mixed.pt --init logs/rsl_rl/atdog_dog_w1_stones_student/direct02/student_12000.pt --lr 0.0003 --steps 8000 --seed 43 --out logs/rsl_rl/atdog_dog_w1_stones_student/direct_mix_repro
```

复测已部署权重

```bash
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py --headless --student --num_envs 80 --seed 42 --check_inputs --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/direct03/student_8000.pt
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py --headless --student --num_envs 160 --seed 137 --check_inputs --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/direct03/student_8000.pt
```

| 固定六桩布局 | 踩齐六桩 | 完整通过 | 触底 |
|---|---:|---:|---:|
| direct02，种子 42 | 10/52 | 6/52 | 46 |
| direct03，种子 42 | 46/52 | 44/52 | 8 |
| direct03，种子 137 | 85/104 | 81/104 | 23 |
| direct04，种子 42 | 8/52 | 0/52 | 52 |

direct04 继续使用新采样的偏移状态微调后退化，不用于部署。只按障碍组首回合计分，平地组不在分母中。

## 历史实验，独立的感知落脚学生（Perception-driven Foothold Planning）

这条实验路线保留原教师与原蒸馏学生。使用下面的专用入口，在容器里的项目根目录执行。旧的 `check_dog_w1_stones_sim.py --student` 仍然读取旧策略。

### 在 Isaac Sim 中观察

```bash
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_foothold.py --num_envs 1 --seed 42 --layout random --speed 0.39 --trace --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/foothold02/support.pt
```

`SupportNet` 使用相对高程和有效掩码预测桩心和连续平台两张热图。输入是倒装 MID-360 的 48×48 栅格，边长 2.4 m。扫描 10 Hz，地图更新 50 Hz。网络通过随机生成的雷达回波和几何标签监督学习，推理期间无需教师、桩序号或地形真值。未知栅格不提供支撑证据。

`WheelPlanner` 在局部里程计系跟踪支撑面，按四轮各自的支撑边沿、可达距离和接触选择摆动腿。连续台面优先滚动。前进使能时参考速度固定为 0.39 m/s，零指令禁止起摆并将轮速目标清零。起步时检查双侧支撑，视野覆盖下一段可达范围时额外检查后续落点。摆动轮须先卸载，再在落点附近连续两个物理步承重。等待超出 0.4 s 会锁停至重置。

`FootholdController` 在专用 Isaac Lab 环境中以 200 Hz 接管腿和轮的执行，使用仿真相对位姿、航向、轮心、接触力和雅可比矩阵。训练产物 `support.pt` 只输出支撑热图，务必配套使用规划器和跟踪器。该实验采用约 20 cm 的方桩、同高台面、两条轮道和前进方向先验。尚未验证任意形状、高度变化、转弯、里程计漂移或实机运行。

### 重新训练感知网络

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_stones_foothold.py --headless --batch 80 --steps 3000 --seed 71 --out logs/rsl_rl/atdog_dog_w1_stones_student/foothold03
```

每批 52 个障碍样本、28 个平地样本。先生成 3 至 9 个候选桩，再随机删除、镜像和改变个别桩的左右侧。纵向扰动 ±6 cm，横向扰动 ±4 cm。扫描位置覆盖起点和途中，横向偏移 ±10 cm，航向扰动 ±0.26 rad。输出目录包含 `support.pt` 和 `support.json`。复测新网络时将检查点路径改为该目录中的 `support.pt`。

### 闭环验证

```bash
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_foothold.py --headless --num_envs 160 --seed 137 --layout random --speed 0.39
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_foothold.py --headless --num_envs 80 --seed 42 --layout missing --missing_index 3 --max_steps 110
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_foothold.py --headless --num_envs 80 --seed 42 --layout floor --max_steps 150
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_foothold.py --headless --num_envs 80 --seed 42 --layout random --speed 0 --max_steps 90
```

闭环成绩只统计障碍组首回合。随机六桩基准改变左右镜像、桩心纵向 ±3 cm 和横向 ±1.8 cm，出生 x 为 0.15 至 0.31 m，y 为 ±4.5 cm，航向为 ±0.09 rad。过桩要求六桩均有接触且在终点停稳。缺桩、整片平地及零指令测试应关注起摆、触底、停车和位移。可用 `--missing_index` 指定移除第 1 到第 6 根桩。单次测试通过不能证明所有缺桩都能安全停车。

### foothold02 实测结果

在 160 个并行环境中，每次统计 104 个障碍回合。种子 42 用于开发调参，种子 137 用于复测。后者在拆分执行器之前运行。触底和锁停可以发生在同一回合。

| 种子 | 踩齐六桩 | 完整通过 | 触底 | 锁停 |
|---|---:|---:|---:|---:|
| 42 | 66 | 57 | 38 | 23 |
| 137 | 66 | 52 | 33 | 28 |

两批完整通过 109/208，仍有较多失稳。种子 42 下移除第三根桩，52 个障碍回合全部锁停，未触底。连续台面 150 个控制步内，前进距离中位数 1.07 m，52 个回合均无完成换步。零指令 90 个控制步内，最大前进距离中位数 4.8 mm，包含初始落地过程。

## 当前 Teacher 的复测与续训

从指定提交 `ee2f0f4` 上的工作区出发，使用同一个 `2026-12-12_16-25-03_flatwarm_dec10_finetune/model_100.pt`、种子 42、32 个环境复现。修复前 22 个桩组回合中 21 个因机身碰撞终止，1 个超时，最大 x 中位数 0.43 m。修复支撑与换步后，原模型通过 19/22。随后增加六桩接触校验、平滑制动，用 256 个环境微调 48 轮，共 393216 个环境步。训练末轮日志为 `Episode_Termination/stones_goal=0.4628` 和 `Episode_Reward/stone_success=18.1114`。这两个训练统计量包含混合环境及滚动窗口，应另外评估桩组通过率。

微调结束后，在相同模型上调整航向控制增益与支撑力分配。种子 42 和 137 的桩组通过数分别从 78/90、78/90 提高至 81/90、82/90。最终版本的支撑合力目标前移 25 mm，航向误差及角速度增益为 2.6 和 0.14。训练日志记录的是调整前的控制器。所有复测均保留物理随机化、六桩接触与稳定停车条件。

| 最终控制器 | 随机种子 | 并行环境数 | 踩齐六桩 | 过桩且稳定停车 | 成功奖励次数 |
|---|---:|---:|---:|---:|---:|
| Teacher | 42 | 128 | 81/90 | 81/90 | 81 |
| Teacher | 137 | 128 | 83/90 | 82/90 | 82 |
| Teacher | 2026 | 256 | 167/179 | 161/179 | 161 |
| 关闭策略残差 | 2026 | 256 | 168/179 | 163/179 | 163 |

Teacher 合计成功 324/359（90.3%）。种子 2026 未参与调参。该组关闭残差后多通过 2 个回合，本次实验无法证明 48 轮微调改善了规划器的通过率。主要提升来自规划与支撑控制。固定图纸、仿真动力学和静态地图裁剪限制了结论的适用范围。评估摘要保存在检查点同目录的 `stones_evaluation.txt`。

在容器内复测新模型，保留 35% 平地环境，分母只取桩组首个完整回合。

```bash
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py --headless --num_envs 128 --seed 42 --check_inputs --checkpoint logs/rsl_rl/atdog_dog_w1_stones_map_teacher/2026-12-12_19-24-01_stones_roll_ik/model_48.pt
```

`--check_inputs` 固定本体历史，分别清零局部图和足端计划并检查动作是否变化。该检查只能说明网络使用输入。固定图纸下的机身参考里程、落点轨迹和重力补偿由仿真控制器提供，单独导出的 Actor 输出为残差，部署时还要实现相同的控制器。

从微调检查点继续训练 200 轮的示例命令如下。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0 --headless --num_envs 256 --resume --load_run 2026-12-12_19-24-01_stones_roll_ik --checkpoint model_48.pt --max_iterations 200
```

要从本次使用的旧模型重新热启动，可运行以下命令。

```bash
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task RobotLab-Isaac-Velocity-StonesLegacy-ATDog-DogW1-v0 --headless --num_envs 256 --max_iterations 48 --him_init_checkpoint logs/rsl_rl/atdog_dog_w1_stones_map_teacher/2026-12-12_16-25-03_flatwarm_dec10_finetune/model_100.pt --run_name stones_roll_ik
```

### 两个指标为什么会同时为零

`ee2f0f4` 的终点逻辑要求机身距中心不超过 10 cm，线速度低于 0.1 m/s 且角速度低于 0.1 rad/s，保持 0.5 s。工作区已有较宽的稳定窗口，但两版仍把 `stone_success` 绑定在首次成功事件上。只要没有回合完成稳定停车，终止计数和奖励就都为零。基线仿真记录的是工作区版本。

- 基线首个跟踪环境在 0.4 s 内机身高度由 0.607 m 降至 0.415 m，左前轮仍停在平台边缘。支撑腿关节目标跟随当前位置，缺少承重前馈。摆动腿的逆解又直接覆盖了策略输出。
- 旧顺序要求左后轮先复踩 S1，再允许右前轮去 S2。支撑轮滚动受锚点限制，同时前后同侧目标只隔 8 cm。现在按参考里程错开前后轮，在换步间隙滚动交接。
- 旧制动从 x=2.20 m 开始，按距离平方缩小指令。即使完全跟速，按 0.25 m/s 巡航，从起点 x=0.30 m 到达 x=2.92 m 也约需 22 s，已超过 20 s 回合。现在让后轮登台后再减速。
- 机身接触失败锁存和一次性惩罚过去依赖回合步数等于零。现在按重置环境编号显式清除，足端计划、接触记录和物理时钟一并重置。

## 图纸、地图与坐标

两端平台均为 1200 × 1200 × 200 mm，中间六个方桩均为 200 × 200 × 200 mm，总长 4300 mm。以起点平台中心为水平原点，地面为零高，按行进方向排列的桩中心如下。

| 桩 | x（m） | y（m） | z（m） |
|---|---:|---:|---:|
| 1 | 0.80 | +0.20 | 0.10 |
| 2 | 1.10 | −0.20 | 0.10 |
| 3 | 1.40 | +0.20 | 0.10 |
| 4 | 1.70 | −0.20 | 0.10 |
| 5 | 2.00 | +0.20 | 0.10 |
| 6 | 2.30 | −0.20 | 0.10 |

终点平台中心 x 为 3.10 m。桩中心取立方体的几何中心，支撑顶面高度为 0.20 m。碰撞几何和地图从同一份尺寸生成。

左轮 FL、RL 走 S1、S3、S5，右轮 FR、RR 走 S2、S4、S6。规划器按固定图纸给出轮心参考点。首轮换步依次为 FL、FR、RL、FL、RR。轮子在支撑段沿桩面滚动，摆动段只有一条腿获得抬升参考，最大净空 7.5 cm。实际支撑轮数由接触动力学决定。支撑力前馈、阻尼逆运动学（IK）及轮速补偿共同跟踪轨迹，Teacher 调节腿部位置和轮速残差。实际踩桩由接触、轮心高度和桩面覆盖共同确认，单纯经过参考时间不会增加踩桩计数。

为减少后轮换桩时对角前轮被动离地，后轮在桩面先慢后快，保持正向滚动，支撑段中点相对匀速轨迹延后 3.5 cm。右前轮登上终点平台的目标 x 调至 2.64 m。左前轮第三次起摆起，教师依据前轮轮心高度和竖直速度为支撑中的前轮增加最多 35 N 的向下补偿，计划摆动轮不加力。旧学生需要重新蒸馏才能学习修改后的教师动作。

`tests/check_dog_w1_stones_sim.py` 按 RR→FL 和 RL→FR 分别统计对角前轮高出支撑面对应轮心高度 1 cm 以上的比例。帧统计以箭头左侧的后轮高出 1 cm 的帧为分母。事件统计以后轮竖直接触力从不超过 2 N 升至超过 2 N、轮心高度误差小于 2.5 cm 且 100 ms 前高出 1.5 cm 的接触为分母。两项均限定首回合、参考进度 0.32 至 2.94 m 且机身投影重力 z 小于 −0.9。接触事件可能包含重复触地，需结合完整过桩率判断效果。

训练初始化时根据图纸生成完整静态高程图。导出的 NumPy 文件按 `height_m[ix, iy]` 索引，另含格心坐标和六个桩中心的三维坐标。sim2sim 阶段验证传感器建图接口，sim2real 阶段接入实机雷达建图。[完整高程图](data/dog_w1_stones_elevation.npz) · [俯视预览](imgs/dog_w1_stones_elevation.png)

## 教师观测

| 使用者 | 输入 | 形状 |
|---|---|---|
| Actor 本体历史 | 六帧本体观测 | [B, 354] |
| Actor 地形编码器 | 从特权观测提取的局部高程图、六个桩中心和四轮计划 | [B, 640]、[B, 18]、[B, 13]，编码后为 32 维 |
| Actor 完整输入 | 当前 59 维本体帧、HIM 估计特征和地形编码 | 由网络内部拼接 |
| Critic | 本体特权观测、局部图、完整图、桩中心、地图位姿和足端计划 | [B, 2802] |

整幅障碍高程图覆盖 4.30 × 1.20 m，分辨率 0.05 m，在场地坐标系中存为 86 × 24 格。局部图的 x 轴向前，范围 [−0.40, 1.20) m，y 轴向左，范围 [−0.50, 0.50) m，z 轴与重力方向相反。按格心采样，高程相对机身原点，单位为米。平地回合返回平地高程，六个中心和足端计划置零。当前仿真地图由图纸静态生成，再按机器人位置和航向裁剪为局部图，并非实时传感器扫描。HIM 估计器仅使用本体历史。Actor 推理时由 runner 从特权观测提取局部图、桩中心和足端计划，经地形编码器生成 32 维特征；因此虽然基础 Actor 历史为 354 维，地图仍会影响策略动作。Critic 接收完整静态地图、桩中心和地图位姿。

## 学生雷达输入约定

> 新版学生使用倒装 MID-360。雷达几何中心在 base 系 (0.15, 0, 0.20) m，绕 X 轴旋转 180°，X 向前、Y 向右、Z 向下。栅格以雷达中心为原点，只跟随航向，行沿 X，列沿 Y。两轴范围均为 [−1.2, 1.2) m，每格 5 cm。输入 `[B,2,48,48]` 的第一通道为相对雷达中心的竖直高程（向上为正），第二通道为有效掩码。未知格填 [0, 0]。10 Hz 扫描，50 Hz 重投影，历史保留 4 秒。教师仍使用 32 × 20 真值图。下文旧学生的成绩和检查点仅供历史参考，需重新采样、训练并导出学生才能使用新接口。

学生的外部感知输入为 float32 张量 `lidar_elevation[B, 2, 48, 48]`。第 0 通道为米制高程，第 1 通道为有效掩码，有效为 1。未知格两个通道都填 0。有效且与雷达原点等高的格填 [0, 1]。索引先 x 后 y，首格中心位于 (−1.175, −1.175) m。`stones_layout.py` 中的 `lidar_elevation_tensor(height_m, valid)` 可将已配准的栅格封装为该输入。学生采用 MID-360 首回波近似和 4 秒历史配准，只输入本体历史与双通道栅格。新版学生蒸馏教师的完整关节目标，执行时只需关节缩放和底层 PD 控制。旧版残差学生仍依赖规划器。详见[学生蒸馏与评估](../梅花桩.md#6-学生怎样从教师学习)。

## 指令与验收

固定 65% 桩组与 35% 平地组。桩组起点 x 为 0.27–0.32 m，y 为 ±0.03 m，巡航指令为 0.385–0.395 m/s，轮速限幅 12 rad/s。参考时钟独立于 PPO 的随机初始回合长度。后轮登台后逐渐制动。平地组直接执行原有动作。

`stones_goal` 要求实际踩过六桩、机身 x 距终点中心不超过 0.18 m、四轮均在平台安全区域接触、线速度小于 0.18 m/s、角速度小于 0.20 rad/s、直立余弦大于 0.90，连续保持 0.30 s。成功为真实终止，`stone_success` 同步发放一次 +600。桩间地面接触持续 0.12 s 判失败。评估脚本在环境重置前捕获事件，校验成功和奖励一一对应。

## 图纸版首次验证

教师从 Tires 的 `model_82100.pt` 热启动，以 256 个并行环境运行 100 轮 PPO，共采样 614400 步。用种子 42、64 个环境对两份策略分别评估，每个环境统计首个完整回合，其中 32 个为梅花桩回合。

| 指标 | Tires 盲策略 | 第 100 轮教师 |
|---|---:|---:|
| 完整过桩 | 0/32 | 0/32 |
| 石块回合接触轮踩边比例（按环境步平均） | 29.80% | 23.26% |
| 平地直行离地轮步比例 | 3.31% | 31.84% |

以上为此前旧图纸验证记录，不能作为当前 1200 mm 平台、完整图 Actor 的训练验收结果。

## 雷达选腿与换步反馈实验

在 Isaac Sim 中使用原有 `lidar48_v2` 学生，附加 `TerrainFeedback`。运行时用 50 Hz 的 `observe` 更新每个环境独立的三列状态，分别为首桩侧、进度修正量和步态模式。重置时清零。200 Hz 的 `forward` 接收历史、栅格和状态。学生原文件及 MuJoCo 控制器没有随之更新。

```bash
/workspace/isaaclab/isaaclab.sh -p tests/check_dog_w1_stones_sim.py \
  --student --terrain_feedback --show_lidar \
  --layout mirror --num_envs 1 --seed 42 \
  --checkpoint logs/rsl_rl/atdog_dog_w1_stones_student/lidar48_v2/student_4200.pt
```

| --layout | 测试内容 |
|---|---|
| normal | 原六桩 |
| mirror | 所有桩的横向坐标取反 |
| shift | 第 2、4 桩前移 5 cm |
| floor | 连续平面，观察滚动，可加 --max_steps 150 |

批量对照改为 `--headless --num_envs 80`，去掉 `--show_lidar`。去掉 `--terrain_feedback` 可比较旧学生。场景配置同步调整物理碰撞、模拟首回波和触桩统计，布局名和桩真值不传入控制层。连续面单独统计位置，不使用六桩成功判据。测试脚本自动生成前进命令。

雷达根据前方两侧的支撑密度选择连续面滚动、左侧先迈、右侧先迈或等待。进入交错桩后锁定首桩侧，对右侧先迈的情况同时镜像栅格、机身反馈和关节动作。根据相邻支撑中心间距相对 30 cm 的偏差，按每个地图帧最多 1.5 mm 修正进度。该修正限于前中段，不会生成任意新落脚点。不能由此推断能处理缺桩、不规则排列或其他高度。等待时输出零归一化动作，不保证机器人悬腿时能平衡。
