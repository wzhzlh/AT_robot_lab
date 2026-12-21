# Wall 任务训练说明

> 文档定位：当前越墙任务详细入口。本项目障碍训练约定为 65% 障碍、35% 平地；当前代码仍为 50% 墙回合，修改前请以代码实际采样为准，不要按旧比例做验收结论。完整索引见 [docs/README.md](docs/README.md)。

单面正向越墙 + 平地混合指令。墙回合里速度被硬约束，必须靠**针对性抬腿**（轮子继续滚动辅助）完成越墙，平地回合保持轮驱横滚、抬腿横移/转向的既有行为。

---

## 1. 代码位置

| 内容 | 文件 |
|---|---|
| 环境 / 场景 / 奖励权重 | `source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/dog_w1/wall_env_cfg.py` |
| 速度指令（分阶段 vx） | 同目录 `commands.py`（`DogW1WallVelocityCommand`） |
| 越墙状态机 | 同目录 `wall_response.py`（`WallContactState`） |
| 奖励 / 判定函数 | 同目录 `wall_rewards.py` |
| 注册名 | `RobotLab-Isaac-Velocity-Wall-ATDog-DogW1-v0`（agent：`rsl_rl_him_cfg_entry_point`） |
| 单测 / 仿真冒烟 | `tests/test_dog_w1_wall.py`、`tests/test_dog_w1_wall_response.py`、`tests/check_dog_w1_wall_sim.py` |

---

## 2. 场景与回合

| 项 | 值 |
|---|---|
| 场地 | `arena_grid=3`（3×3）、`arena_size=4.0 m`、`arena_gap=2.0 m` |
| 墙 | `wall_x = half_size + thickness/2`（≈2.04 m）、长 4.16 m、厚 0.08 m、高 0.31 m、逐回合高度抖动 ±0.02 m |
| 控制 | sim `dt=0.005`、`decimation=4` → 50 Hz；回合 18 s |
| 机器人 | dog_w1（12 腿关节 + 4 轮），轮半径 0.0765 m |

---

## 3. 指令逻辑（墙回合 vs 平地回合）

每回合**只在 reset 时采样一次**（`resampling_time_range = episode_length+1`），回合内按几何位置实时改写 vx：

- 回合类型：墙 50% / 平地横移 13% / 平地转向 13% / 平地直滚 14% / 零速 10%
- 墙回合目标速度由三段拼接（`commands.py`）：

```
approach = clamp((near_face - r - 前轮最前 x) / wall_braking_distance, 0, 1) ** 2   # 1.2 m，平方 ramp
recovery = clamp((后轮最后 x - far_face - r) / wall_recovery_distance, 0, 1)          # 0.30 m
vx = climb_speed + (approach_speed - climb_speed) * approach
                  + (landing_speed - climb_speed) * recovery
```

| 阶段 | 目标 vx |
|---|---|
| 接近 | approach_speed（Flat 采样值，约 0.3–0.7 m/s） |
| 减速区（离墙 1.2 m 起） | 按平方 ramp 向 `climb_speed` 收敛 |
| 贴墙 / 爬墙 | `climb_speed` ∈ [0.12, 0.30] m/s |
| 四轮过墙 | 拉向 `landing_speed = 0.1` m/s |

**速度硬约束（只作用于墙回合）**：

- 软容差 `+0.10 m/s`：`wall_forward_overspeed`（权重 −100，线性）按超出量连续扣分
- 硬容差 `+0.35 m/s`：`Episode_Termination/wall_overspeed` 当步终止，并否决同一步的成功奖励
- 平地回合完全不使用这两项

---

## 4. 越墙状态机（`WallContactState`）

| stage | 含义 |
|---|---|
| 0 | 接近，尚未有效触墙 |
| 1 | 前腿/前轮/机身首次有效接触（过滤力 > 6 N） |
| 2 | 前轮搭顶 / 骑跨 |
| 3 | 清墙（机身 + 四轮越过远侧墙面，且在 lane 内） |
| 4 | 失败（`response_timeout = 14 s`，或机身持续顶墙 > 0.5 s） |

关键里程碑（都是"首次达成才付分"）：

| 事件 | 条件 | 用途 |
|---|---|---|
| `front_top` | 前轮轮底贴墙顶 ±0.035 m 且有向上反力，后轮仍在近侧撑地，`climb_step==0` | 真正"搭顶承重" |
| `mounted` | 两前轮都搭顶 + 后轮撑地 + **前轮平均高度 > 后轮 +0.02 m** | 进入 stage 2 |
| `straddled` | 前轮已落远侧地面 + 后轮仍在近侧 + 机身横跨墙 ±0.25 m | 骑跨 |
| `sequence` / `transfer` | `climb_step` 跳变 / 骑跨阶段的前移 | 阶段推进奖励 |
| `swing_eligible` | 每轴"最先触墙"的轮子（到远沿后释放给下一轴） | 抬轮/净空/滚动计分的对象 |
| `lift` / `lift_hold` / `lift_progress` | 轮子相对机身抬升到 `墙高+轮半径+0.02` 的比例 | 抬腿引导主信号 |

---

## 5. 奖励结构（当前权重）

**主目标**

| 项 | 权重 | 说明 |
|---|---|---|
| `wall_task` | 10 | 前进进度 ×3.0 + 成功一次性 +20（`departure_distance=0.18`） |
| `wall_sequence` / `wall_transfer` / `wall_traverse_guide` | 35 / 20 / 8 | 阶段推进、骑跨前移、贴墙位移×抬升比例 |
| `wall_front_top` | 5 | 搭顶承重（一次性） |
| `wall_response_clear` | 10 | 清墙 |
| `wall_stop_after_clear` / `wall_departure_progress` | 5 / 6 | 清墙后稳定计时 / 稳定后继续脱离 |

**抬腿与轮子（越墙主行为）**

| 项 | 权重 | 说明 |
|---|---|---|
| `wall_response_lift` | 30 | 首个触墙轮抬到接近墙顶（`lift_sigma=0.16`） |
| `wall_lift_hold` | 12 | 抬升过程中的持续分（抬到一半也按比例给） |
| `wall_lift_progress` | 8 | 每轮刷新最高抬升高度 |
| `wall_response_wheel` | 25 | 贴墙时轮子沿墙滚动（轮面目标速度 = `1.7×v_cmd`，带宽 0.15 m/s） |
| `wall_response_hip` | 3 | 髋外摆 `0.10 ± 0.06 rad` 让位 |
| `wall_flat_roll` / `wall_partner_advance` | 20 / 12 | 平地轮驱直滚 / 同轴伙伴轮跟进 |

**惩罚**

| 项 | 权重 | 说明 |
|---|---|---|
| `wall_forward_overspeed` | −100 | 墙回合超软容差（+0.10 m/s）的线性扣分 |
| `wall_base_clearance` | −120 | 机身与墙重叠区高度不足（目标 = 墙顶 + 0.18 m） |
| `wall_foot_clearance` | −40 | 贴墙轮净空不足（**正在上升的轮子免罚**，`rise_speed=0.03`、`near_margin=0.06`） |
| `wall_pitch_posture` | −40 | 攀爬阶段抬头（`sin(pitch) > 0.18`，约 10°）开始扣分 |
| `wall_rolling_posture` | −20 | 平地/恢复阶段折腿、倾斜、后轮内收 |
| `wall_hind_alignment` | −6 | 骑跨时后膝/后轮内收或左右反转 |
| `wall_stall` | −6 | 触墙后 1 s 内无 3.5 cm 推进 |
| `wall_response_recovery` | −40 | 落地期间角速度超 0.7 rad/s 的连续扣分 |
| `wall_response_slip` / `wall_response_collision` | −3 / −0.15 | 贴墙空转打滑 / 机身撞墙 |
| `wall_flat_slip` | −4 | 平地轮底切向滑移 |
| `base_height_l2` | −120→**−20** | 远离墙 −120@0.365 m；贴墙（`|x−wall_x|<0.45`）等效 −20，允许机身抬到墙顶之上 |
| `feet_distance_y_exp` | 3 | 站距 0.44 m；**墙回合 stage 1/2 归零**，不再奖励外撇 |
| `is_terminated` | −2 | 提前终止固定罚，防止"摔车重开" |

---

## 6. 成功 / 失败判定

**成功（`Episode_Termination/wall_success`）** = `landed` 后同时满足：

- `candidate`：四轮 x ≥ 远侧墙面 + 0.05、四轮 z < 0.10、base.x ≥ 墙面 + 0.12、base.z ∈ [0.25, 0.60]、`|g_z| ≥ 0.85`、`|ω| < 0.7`、`|v| < 1.15`
- 稳定 ≥ `stable_duration = 0.13 s`
- `vx > 0.05` 且 base.x ≥ 落地点 + `0.18 m`
- 当步未触发超速硬容差

注意：该指标的分母是**全部回合**，墙回合只占 50%，所以上限 0.5；看趋势用 `wall_success / 0.5` 归一化。

**失败**：`wall_overspeed`（超硬容差）、`wall_response_failed`（14 s 超时 / 机身顶墙 0.5 s）、`wall_out_of_lane`、`bad_orientation`（倾角 > 1.4 rad）

---

## 7. 观测 / 动作 / 网络

- Policy 单帧 59 维（phase / ang_vel / gravity / command / joint_pos / joint_vel / action），HIM 历史 6 帧 → **354**
- Critic 62 维 ×6 = 372（额外有真实线速度等特权信息）
- 动作 16 维：12 腿位置（scale 灵敏度由 `dog_w1_joint_pos_scale()` 定）+ 4 轮速度（scale 5.0）
- Actor 看不到墙距与自身线速度——**"还剩多远该减速"只能从 command 的下降里间接推断**，这是指令 ramp 必须提前的直接原因

---

## 8. 训练过程与参数修改记录

| 阶段 | 现象 | 改动 | 结果 |
|---|---|---|---|
| ① 初版 | 贴墙实际 vx 2.5–2.9 m/s，指令仅 0.22–0.36（7–10 倍），靠冲量过墙仍判成功 | — | 成功率虚高、姿态不可部署 |
| ② 堵超速漏洞 | — | 软容差 +0.10（−100 线性）、硬容差 +0.35 直接终止、成功判定排除超速；平地回合豁免 | 回放 0 超速；但策略改为**贴在墙前不动**：贴墙 vx 均值 0.038、骑跨样本 0、success 0 |
| ③ P0–P4 | 能刹不能爬：`wall_sequence/front_top/lift` 全 ≈ 0 | ① `base_height_l2` 贴墙降权（−120→−20，`|x−wall_x|<0.45`）② `wall_base_clearance` −50→−120、余量 0.13→0.18 ③ `wall_foot_clearance` −80→−40、`near_margin` 0.12→0.06、加 `rise_speed` 免罚 ④ `lift_sigma` 0.08→0.16、`hip_target` 0.20→0.10/`hip_sigma` 0.06、新增 `wall_lift_hold=12`、`lift_progress` 3→8、`response_lift` 14→30 ⑤ `feet_distance_y` 在 stage 1/2 归零 ⑥ 制动 `0.75→1.2 m` 且 ramp 平方化 ⑦ 墙高课程下调 | 12-47-28 / 13-31-01：`wall_success` 0.459–0.473（≈92–95% 的墙回合）、前/后清墙率 99%/98%、超速终止 0.9%、`stable_given_cleared` 0.97 |
| ④ 姿态修正 | 出现"抬头扑墙"：机身 pitch 向上、单侧轮离地、前轮飞过墙面不搭顶 | ① `mounted` 判据由 `projected_gravity_b[0] < -0.05`（等于**强制抬头**）改为"前轮平均高度 > 后轮 + 0.02 m" ② 新增 `wall_pitch_posture` −40（stage 1/2，`sin(pitch)>0.18` 起罚）③ `lift/lift_hold/lift_progress/traverse_guide` 全部乘 `pitch_gate = exp(-0.5·(sin(pitch)/0.18)²)` | 待续训验证 |
| ⑤ 待办 | "抢跨"：`sequence`/`transfer` 只要 `straddled`（前后轮都在地面）就能拿满，不要求真的搭顶（`front_top` 仅 0.15 分/回合） | 建议 `sequence`/`transfer` 乘以 `front_top_seen.all()` 门控，并给 `straddled & ~front_top_seen` 负信号 | 未实施 |

---

## 9. 关键监控指标

```
Episode_Termination/wall_success      目标：归一化后 > 0.9
Episode_Termination/wall_overspeed    应 < 1%
Episode_Termination/wall_response_failed
Metrics/wall/front_pair_clear_rate    前轮清墙率
Metrics/wall/hind_pair_clear_rate     后轮清墙率
Metrics/wall/stable_given_cleared     清墙后稳定率 → 低说明落地冲击/瞬时门限问题
Metrics/wall/departed_given_stable    稳定后脱离率 → 低说明 departure/landing_speed 问题
Metrics/wall/timer_breaks_wheel_height / base_height / angular_speed   稳定计时被打断的原因分布
Episode_Reward/wall_front_top         真搭顶事件；≈0 说明在"抢跨"
Episode_Reward/wall_pitch_posture     抬头惩罚；长期≈0 说明不再抬头
Episode_Reward/wall_lift_hold / wall_response_lift   抬腿主信号
```

---

## 10. 踩过的坑（经验）

1. **只奖励成功 → 学会冲量过墙**：`progress` + `success_bonus` 是位移与结果导向，2.3 m/s 的轮面速度上限足够撞过去。
2. **只加速度约束 → 学会停在墙前**：不触墙就没有后续惩罚，`wall_stall` 不足以把它推上墙。
3. **机身高度跟踪与越墙需求冲突**：`base_height_l2 = −120 @ 0.365 m` 与 `wall_base_clearance` 要求 0.43 m 叠加后的平衡点是 0.384 m，只比墙顶高 8 cm，抬轮必然变成"腿摊平"的桥式姿态。解法是贴墙降权，不是加大抬腿权重。
4. **一次性奖励的后置条件写错会造成姿态作弊**：`mounted` 里用 `projected_gravity_b[:,0] < -0.05` 当"前轮比后轮高"的代理，等于规定"必须抬头"，直接把策略推向抬头扑墙。
5. **抬轮奖励必须在进行中就给分**：只有"接近墙顶那一刻"才给分的窄窗口，会让"抬到一半"一直净亏（净空惩罚在罚、奖励给不到），策略宁愿不抬。

---

## 11. 常用命令

```bash
# 续训（容器内）
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task=RobotLab-Isaac-Velocity-Wall-ATDog-DogW1-v0 --agent=rsl_rl_him_cfg_entry_point \
  --num_envs=512 --headless --resume \
  --load_run=<run_name> --checkpoint=model_<iter>.pt --run_name=<new_name>

# 回放观感
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task=RobotLab-Isaac-Velocity-Wall-ATDog-DogW1-v0 --agent=rsl_rl_him_cfg_entry_point \
  --checkpoint=<path>/model_<iter>.pt --num_envs=100

# 速度分布测量（贴墙 vx vs 指令）
/workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/measure_wall_speed.py \
  --task=RobotLab-Isaac-Velocity-Wall-ATDog-DogW1-v0 --agent=rsl_rl_him_cfg_entry_point \
  --checkpoint=<path>/model_<iter>.pt --num_envs=100 --headless

# 单测
python3 -m unittest discover -s tests -p 'test_dog_w1*.py'
```
