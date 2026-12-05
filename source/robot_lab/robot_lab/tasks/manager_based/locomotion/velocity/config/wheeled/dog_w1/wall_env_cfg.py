"""Wall climb on flat ground, keeping the Flat HIM observation/action interface."""

from isaaclab.envs.mdp import apply_external_force_torque, randomize_rigid_body_material
from isaaclab.managers import ObservationTermCfg as ObsTerm
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.managers import EventTermCfg as EventTerm, RewardTermCfg as RewTerm, TerminationTermCfg as DoneTerm, SceneEntityCfg
from isaaclab.utils import configclass

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from .flat_env_cfg import ATDogDogW1FlatEnvCfg, ATDogDogW1RewardsCfg
from .rewards import (
    PhaseContactReward, PhaseSwingClearance, standing_contact, lateral_velocity_error,
    wheel_ground_slip, stationary_wheel_velocity, standing_joint_velocity,
    standing_posture, standing_base_velocity,
)
from .commands import DogW1WallVelocityCommand
from .wall_response import WallContactState, wall_motion_component, wall_response_failed
from .wall_rewards import wheel_fore_aft_posture, wheel_contact_forces, WallHindAlignment, wall_rolling_posture, WallTraversalReward, wall_success, wall_stop_after_clear, wall_departure_progress, wall_landing_recovery, WallOutOfLane, wall_failure, wall_forward_speed_excess, wall_overspeed, wall_velocity_tracking, WallFootClearance, wall_base_clearance, wall_base_height, wall_feet_distance_y


def wall_configure_task_reward_values(cfg):
    """Wall 基础奖励的独立配方；不从 Flat 读取权重。"""
    rewards = cfg.rewards

    # --- 终止与机身姿态：先保证不摔倒、不弹跳、不过度倾斜 ---
    rewards.is_terminated.func = wall_failure
    rewards.is_terminated.weight = -2.0  # 提前终止固定罚，避免策略故意摔倒重开
    rewards.lin_vel_z_l2.weight = -2.0  # 抑制机身 z 向跳动
    rewards.ang_vel_xy_l2.weight = -15.0  # 抑制 roll/pitch 角速度，减少点头与侧翻
    rewards.flat_orientation_l2.weight = -16.0  # 机身偏离水平越强，惩罚越大
    # 机身高度跟踪只在远离墙时保持强约束；贴墙/骑跨阶段必须允许抬升，否则
    # 0.30 m 墙 + 0.365 m 目标高度会把"轮子搭顶"变成腿几乎水平的桥式姿态。
    rewards.base_height_l2.func = wall_base_height
    rewards.base_height_l2.weight = -120.0  # 远离墙时为强高度跟踪，目标 0.365 m
    rewards.base_height_l2.params = {
        "target_height": 0.365,
        "near_half_width": 0.45,  # |base_x - wall_x| 小于该值视为贴墙
        "near_scale": 1.0 / 6.0,  # 贴墙时等效权重 -20，让机身能抬到墙顶之上
    }
    rewards.body_lin_acc_l2.weight = -0.0002  # 轻微抑制机身线加速度抖动
    rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [cfg.base_link_name]

    # --- 能耗与平滑：腿关节保留摆动幅度，轮关节只做轻约束 ---
    rewards.joint_torques_l2.weight = -1.5e-6  # 腿力矩成本，量级极小以免压制摆动
    rewards.joint_torques_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_torques_wheel_l2.weight = -0.005  # 轮力矩成本，避免空转烧电机
    rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_vel_l2.weight = 0.0  # 腿速惩罚关闭，摆腿需要快速响应
    rewards.joint_vel_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_vel_wheel_l2.weight = -0.005  # 轻微轮速惩罚，不阻碍速度跟踪
    rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_acc_l2.weight = -2e-5  # 腿加速度 L2，动作更平滑易部署
    rewards.joint_acc_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_acc_wheel_l2.weight = -2.5e-6  # 轮加速度 L2，抑制轮速突变
    rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_pos_limits.weight = -30.0  # 靠近关节限位时强惩罚
    rewards.joint_pos_limits.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_vel_limits.weight = -4.0  # 轮速超限惩罚
    rewards.joint_vel_limits.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_power.weight = -1.5e-6  # 机械功率成本，控制发热
    rewards.joint_power.params["asset_cfg"].joint_names = cfg.leg_joint_names

    # --- 站立与姿态正则 ---
    rewards.stand_still.weight = -15.0  # 由 standing_joint_motion / standing_posture 分别约束
    rewards.stand_still.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_pos_penalty.weight = -7.5  # 保留轻姿态正则，给受扰后的调整留空间
    rewards.joint_pos_penalty.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.wheel_vel_penalty.weight = 0.0  # 通用轮速惩罚关闭，交给零命令专用项
    rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.wheel_vel_zero_cmd_l2.weight = -20.0  # 零命令时惩罚轮速，配合 parking brake 站稳
    rewards.wheel_vel_zero_cmd_l2.func = stationary_wheel_velocity
    rewards.wheel_vel_zero_cmd_l2.params = {
        "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.wheel_joint_names, preserve_order=True),
        **{key: cfg.observations.policy.phase.params[key]
           for key in ("command_name", "translation_threshold", "yaw_threshold")},
    }
    rewards.wheel_vel_variance.weight = 0.0  # 不强制四轮同速，转向需要差速
    rewards.wheel_vel_variance.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_mirror.weight = 0.0  # 不强制镜像，允许侧向步态
    rewards.joint_mirror.params["mirror_joints"] = [
        ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
        ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
    ]

    # Dog2 distance_y convention requires FL, FR, RL, RR (+Y,-Y,+Y,-Y).
    # Nominal dog_w1 wheel centers are y ~= +/-0.22 m (not dog2 calf origins).
    # 轮距每个控制步都计分，仅作轻量姿态引导，避免超时累积分压过越墙收益。
    rewards.feet_distance_y_exp.weight = 3.0
    rewards.feet_distance_y_exp.func = wall_feet_distance_y  # 墙回合响应/骑跨阶段置 0，避免奖励外撇
    rewards.feet_distance_y_exp.params = {
        "stance_width": 0.44, "std": 0.18,
        "asset_cfg": SceneEntityCfg(
            "robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        ),
    }

    # --- 动作平滑与接触安全 ---
    rewards.action_rate_l2.weight = -1.05  # 保留动作平滑约束，给越墙时快速收腿留出余量
    rewards.undesired_contacts.weight = -30.0  # 非足端接触强惩罚
    rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{cfg.foot_link_name}).*"]
    rewards.contact_forces.weight = -1.5e-4  # 足端落地冲击惩罚
    rewards.contact_forces.params["sensor_cfg"].body_names = [cfg.foot_link_name]

    # --- 速度跟踪：主任务奖励，权重最高 ---
    rewards.track_lin_vel_xy_exp.func = wall_velocity_tracking
    rewards.track_lin_vel_xy_exp.params = {"command_name": "base_velocity", "std": 0.15}
    rewards.track_lin_vel_xy_exp.weight = 35.0  # xy 线速度跟踪主奖励
    rewards.track_ang_vel_z_exp.weight = 35.0  # 偏航角速度跟踪奖励

    # --- 步态：旧的腾空/足高项关闭，统一由相位目标驱动 ---
    rewards.feet_air_time.weight = 0.0  # 由相位接触目标取代
    rewards.feet_air_time.params["threshold"] = 0.35
    rewards.feet_air_time.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_contact.weight = 3.0  # 相位匹配的支撑/摆动奖励，权重大以稳定步态
    rewards.feet_contact.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_contact_without_cmd.weight = 4.0  # 零命令时鼓励四轮支撑
    rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_stumble.weight = 0.0  # 绊脚项关闭
    rewards.feet_stumble.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_slide.weight = 0.0  # 轮底滑移惩罚，按接触门控
    rewards.feet_slide.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_slide.params["asset_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_height.weight = -0.0  # 绝对足高项关闭
    rewards.feet_height.params["target_height"] = 0.07
    rewards.feet_height.params["asset_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_height_body.weight = -0.0  # 相对机身足高项关闭
    rewards.feet_height_body.params["target_height"] = -0.29
    rewards.feet_height_body.params["asset_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_gait.weight = 0.0  # 原同步步态项关闭
    rewards.feet_gait.params["synced_feet_pair_names"] = (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot"))
    rewards.feet_air_time_variance.weight = 0.0  # 腾空方差项关闭
    rewards.feet_air_time_variance.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.upward.weight = 2.0  # 保持机身朝上，给投影重力朝上分量正奖励

def wall_configure_dog_w1_phase_swing_reward(cfg):
    """摆动相抬轮目标：轮心位置扣除实测轮半径；地形任务用高度扫描器取地面高度。"""
    phase_params = cfg.observations.policy.phase.params
    cfg.rewards.phase_swing_clearance = RewTerm(
        func=PhaseSwingClearance,
        weight=0.0,  # Wall 关闭地面摆动高度约束，由墙附近的间隙目标替代
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
            ),
            "command_name": phase_params["command_name"],
            "cycle_time": phase_params["cycle_time"],
            "stop_cycle_time": phase_params["stop_cycle_time"],
            "stop_duration": phase_params["stop_duration"],
            "translation_threshold": phase_params["translation_threshold"],
            "yaw_threshold": phase_params["yaw_threshold"],
            "phase_offset": 0.5,  # FL/RR 与 FR/RL 相差半周期
            "stance_ratio": 0.55,  # 支撑相占比
            "contact_smoothing": 0.07,  # 接触判定平滑窗口
            "foot_radius": cfg.wall_wheel_radius,  # 实测轮半径
            "swing_height": 0.15,  # 摆动相目标离地高度
            "turn_height_bonus": 0.04,  # 原地转向时额外抬轮
            "terrain_sensor_cfg": None,  # 地形任务用高度扫描器，平地不用
        },
    )

def wall_configure_rewards(cfg):
    """组装本任务奖励：相位目标 -> 权重 -> 接触/滑移，再追加任务专属项。"""
    wall_configure_dog_w1_phase_swing_reward(cfg)
    wall_configure_task_reward_values(cfg)

    cfg.rewards.lateral_velocity_error = RewTerm(
        func=lateral_velocity_error, weight=-20.0,  # 密集横向误差，避免指数奖励在大误差处梯度消失
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )
    # 平面轮底切向滑移：只有轮子真的接触地面时才计入。
    cfg.rewards.feet_slide.func = wheel_ground_slip
    cfg.rewards.feet_slide.params = {
        "asset_cfg": SceneEntityCfg(
            "robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        ),
        "sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        ),
        "wheel_radius": cfg.rewards.phase_swing_clearance.params["foot_radius"],
    }

    # Dog2-style standing recovery: penalize residual movement while allowing correction.
    cfg.rewards.standing_joint_motion = RewTerm(
        func=standing_joint_velocity, weight=-0.5,  # 停止命令时抑制腿部残余动作
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.leg_joint_names)},
    )
    cfg.rewards.standing_posture = RewTerm(
        func=standing_posture, weight=-10.0,  # 停止命令时把腿关节拉回标称站立姿态
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.leg_joint_names)},
    )
    cfg.rewards.standing_base_velocity = RewTerm(
        func=standing_base_velocity, weight=-5.0,  # 停止命令时抑制机身残余平动/转动
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )

    swing_params = cfg.rewards.phase_swing_clearance.params
    phase_params = dict(cfg.observations.policy.phase.params)
    cfg.rewards.feet_contact.func = PhaseContactReward
    cfg.rewards.feet_contact.params = {
        **phase_params,
        "sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        ),
        "wall_contact_gait": True,
        "centered": True,  # 每个轮子 +1/-1，避免四轮着地只得半分
        "phase_offset": swing_params["phase_offset"],
        "stance_ratio": swing_params["stance_ratio"],
        "contact_smoothing": swing_params["contact_smoothing"],
    }
    cfg.rewards.feet_contact_without_cmd.func = standing_contact
    cfg.rewards.feet_contact_without_cmd.params = {
        "command_name": phase_params["command_name"],
        "translation_threshold": phase_params["translation_threshold"],
        "yaw_threshold": phase_params["yaw_threshold"],
        "sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        ),
    }

    # Wall-specific objectives. All tunable constants are local to this file.
    feet = SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    cfg.rewards.wall_forward_overspeed = RewTerm(
        func=wall_forward_speed_excess, weight=-100.,
        params={"command_name": "base_velocity", "margin": cfg.wall_speed_soft_margin},
    )
    cfg.rewards.wall_task = RewTerm(
        func=WallTraversalReward, weight=10.,  # 越墙主奖励：前进进度 + 一次性成功奖励
        params={"asset_cfg": feet, "overspeed_margin": cfg.wall_speed_failure_margin,
                "wall_x": cfg.wall_x,  # 墙中心 x
                "wall_thickness": cfg.wall_thickness, "wall_length": cfg.wall_length,  # 墙厚 / 墙长
                    "progress_scale": 3.0, "success_bonus": 20.0,  # 进度系数 / 成功一次性奖励
                    "departure_distance": 0.18, "progress_limit": 0.9, "base_margin": cfg.wall_base_margin, "foot_margin": 0.05,  # 成功后脱离距离 / 进度上限 / 机身与轮子越过墙面的余量
                    "lane_margin": 0.3, "upright_threshold": 0.85,  # 横向安全边距 / 直立重力投影阈值
                    "max_angular_speed": 0.7, "max_linear_speed": 1.15,  # 成功判定的角速度/线速度上限
                    "min_base_height": 0.25, "max_base_height": 0.60,  # 成功判定的机身高度范围
                    "max_foot_height": 0.10, "stable_duration": 0.13},  # 轮子落地高度 / 稳定持续时间
    )
    cfg.rewards.wall_stop_after_clear = RewTerm(func=wall_stop_after_clear, weight=5.0)  # 清墙后奖励稳定计时进展，避免前冲出界
    cfg.rewards.wall_departure_progress = RewTerm(func=wall_departure_progress, weight=6.0)  # 稳定后奖励继续脱离的位移
    cfg.rewards.wall_foot_clearance = RewTerm(
        func=WallFootClearance, weight=-40.,  # 轮子贴墙时净空不足的惩罚（正在抬升的轮子免罚）
        params={"asset_cfg": feet, "wall_x": cfg.wall_x, "wall_thickness": cfg.wall_thickness,  # 轮子 body / 墙几何
                "wall_height": cfg.wall_height,  # 墙高，决定抬轮目标
                "foot_radius": cfg.wall_wheel_radius,  # 轮半径
                "near_margin": .06,  # 只惩罚真正贴到墙面的轮子，避免在 0.2 m 外就被扣分
                "clearance_margin": .02,  # 净空余量
                "rise_speed": .03},  # m/s，轮底上升速度超过该值视为"正在抬"，不计亏空
    )
    cfg.rewards.wall_base_clearance = RewTerm(
        func=wall_base_clearance, weight=-120.,  # 机身与墙重叠时高度不足的惩罚，需足够强才能压过高度跟踪
        params={"wall_x": cfg.wall_x, "wall_height": cfg.wall_height, "overlap_half_width": .28,
                "clearance_margin": .18},  # 目标机身高度 = 墙顶 + 0.18 m，给抬轮留出行程
    )


    # Filtered-contact response. State/reward constants are local to this file.
    # Exactly one body per filtered sensor: Isaac Lab supports one-to-many filtering.
    cfg.rewards.wall_response_hip = RewTerm(
        func=WallContactState, weight=3.0,
        params={
            "feet_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True),  # 四个轮足 body，取轮子世界坐标
            "hip_cfg": SceneEntityCfg("robot", joint_names=["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"], preserve_order=True),  # 四个髋关节，用于髋外展目标
            "contact_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True),  # 轮足接触传感器，判断是否着地
            "wheel_sensors": ["wall_contact_FL_foot", "wall_contact_FR_foot", "wall_contact_RL_foot", "wall_contact_RR_foot"],  # 过滤到墙的四轮接触力，逐轮判定搭顶承重
            "trigger_sensors": ["wall_contact_FL_thigh", "wall_contact_FL_calf", "wall_contact_FL_foot",
                                "wall_contact_FR_thigh", "wall_contact_FR_calf", "wall_contact_FR_foot", "wall_contact_base"],  # 前腿+机身触发响应，首次越过阈值才进入 stage 1
            "base_sensor": "wall_contact_base",  # 机身墙体接触力，持续顶墙超时判失败
            "wall_x": cfg.wall_x, "wall_height": cfg.wall_height,  # 墙中心 x / 墙高
            "wall_thickness": cfg.wall_thickness, "wall_length": cfg.wall_length,  # 墙厚 / 墙长（横向允许范围）
            "foot_radius": cfg.rewards.wall_foot_clearance.params["foot_radius"],  # 轮半径，轮心 z 减去它得到轮底高度
            "clearance_margin": 0.02,       # 抬轮目标 = 墙高 + 轮半径 + 该余量
            "contact_threshold": 6.0,       # N，过滤后的墙体接触力阈值，超过才算有效接触
            "response_timeout": 14.0,       # s，首次有效墙接触后响应阶段最长尝试时间，超时进 stage 4
            "max_base_contact_time": 0.5,   # s，机身持续顶墙超过该时长直接失败
            "base_margin": cfg.wall_base_margin, "foot_margin": 0.05,  # 清墙判定时机身/轮心越过远侧墙面的最小距离 m
            "lane_half_width": max(0.3, cfg.wall_length / 2 - 0.3), "near_margin": 0.12,  # 越墙横向半宽 / 近墙判定范围（墙半厚 + 该值）
            "support_tolerance": .035, "stall_distance": .035, "stall_grace": 1.0, "stall_ramp": 1.0,  # 轮底贴墙/地容差 / 最小前移 / 停滞宽限 / 惩罚爬升时间
            "hip_outward_signs": [1., -1., -1., 1.],  # FL, FR, RL, RR 髋外展方向符号
            "hip_target": 0.10, "hip_sigma": 0.06,  # rad，只给轻微外摆让位，不再奖励大幅外撇
            "lift_sigma": 0.16,            # m，抬轮高度误差带宽，放宽以便覆盖前半程抬升
            "nominal_base_height": 0.365,  # m，轮心高度折算到标称机身高度，避免整体仰起刷抬轮分
            "lift_upright_sigma": 0.35,    # rad，抬轮奖励的机身倾斜门控，45°时仅剩约13%
            "max_pitch": 0.18,             # sin(pitch) 容差，约 11.5°，攀爬阶段抬头超过该值开始扣分
            "lift_pitch_sigma": 0.18,      # 抬头程度对抬轮类奖励的衰减带宽，抬头越多抬轮分越少
            "contact_speed_gain": 1.7,
            "wheel_speed_sigma": 0.15,      # m/s，贴墙滚动目标速度带宽
            "collision_force_cap": 20.0,   # N，机身碰撞力惩罚上限
            "command_name": "base_velocity",
        },
    )
    # --- 姿态与左右对齐：抑制后腿翻转、内收与平地打滑 ---
    # 标称 x 来自 DogW1 默认关节角的正运动学，顺序为 FL、FR、RL、RR。
    cfg.rewards.wheel_fore_aft_posture = RewTerm(
        func=wheel_fore_aft_posture, weight=-10.0,
        params={"feet": feet, "nominal_x": (0.257, 0.264, -0.255, -0.255),
                "roll_tolerance": 0.08, "climb_tolerance": 0.15, "error_scale": 0.12},
    )
    cfg.rewards.wall_rolling_posture = RewTerm(
        func=wall_rolling_posture, weight=-20.0,  # 平地/恢复阶段惩罚折腿、倾斜、后轮内收
        params={"legs": SceneEntityCfg("robot", joint_names=cfg.leg_joint_names),  # 腿部关节
                "feet": SceneEntityCfg("robot", body_names=["RL_foot", "RR_foot"], preserve_order=True),  # 后轮 body
                "min_hind_half_width": 0.16},  # 后轮最小半站宽
    )
    cfg.rewards.wall_pitch_posture = RewTerm(
        func=wall_motion_component, weight=-40.0, params={"component": "pitch_penalty"},  # 攀爬阶段机身抬头惩罚
    )
    cfg.rewards.wall_hind_alignment = RewTerm(
        func=WallHindAlignment, weight=-6.0,  # 骑跨阶段惩罚后膝/后轮向中线内收或左右反转
        params={
            "hind": SceneEntityCfg("robot", body_names=["RL_calf", "RR_calf", "RL_foot", "RR_foot"], preserve_order=True),  # 后小腿与后轮 body
            "knee_margin": 0.08, "wheel_margin": 0.12,  # 后膝 / 后轮横向内收容差
        },
    )
    cfg.rewards.wall_flat_slip = RewTerm(func=wall_motion_component, weight=-4.0, params={"component": "flat_slip"})  # 平地轮底切向滑移惩罚
    cfg.rewards.wall_flat_roll = RewTerm(func=wall_motion_component, weight=20.0, params={"component": "flat_roll"})  # 平地贴地滚动奖励
    cfg.rewards.wall_lift_progress = RewTerm(func=wall_motion_component, weight=8.0, params={"component": "lift_progress"})  # 每轮首次刷新抬轮高度时给分，封顶约 8 分
    cfg.rewards.wall_lift_hold = RewTerm(func=wall_motion_component, weight=12.0, params={"component": "lift_hold"})  # 抬轮进行中的持续分，按当前抬升完成比例计
    cfg.rewards.wall_response_lift = RewTerm(func=wall_motion_component, weight=30.0, params={"component": "lift"})  # 先触墙的轮子抬升并接近墙顶时给分
    cfg.rewards.wall_front_top = RewTerm(func=wall_motion_component, weight=5.0, params={"component": "front_top"})  # 后轮仍在近侧支撑时，每只前轮首次搭顶承重各记一次
    cfg.rewards.wall_sequence = RewTerm(func=wall_motion_component, weight=35., params={"component": "sequence"})  # 越墙阶段推进：搭顶→骑跨→单后轮落地→完全清墙
    cfg.rewards.wall_transfer = RewTerm(func=wall_motion_component, weight=20., params={"component": "transfer"})  # 搭顶/骑跨阶段机身沿 +X 的实际前移，权重最高
    cfg.rewards.wall_traverse_guide = RewTerm(func=wall_motion_component, weight=8., params={"component": "traverse_guide"})  # 抬轮贴墙并跨过墙面时给分，引导四轮依次清墙
    cfg.rewards.wall_partner_advance = RewTerm(
        func=wall_motion_component, weight=12.0, params={"component": "partner_advance"},
    )
    cfg.rewards.wall_response_wheel = RewTerm(func=wall_motion_component, weight=25.0, params={"component": "wheel"})  # 贴墙接地且轮速接近目标速度时给分
    cfg.rewards.wall_stall = RewTerm(func=wall_motion_component, weight=-6., params={"component": "stall"})  # 触发墙交互后长时间无净前移时扣分
    cfg.rewards.wall_response_progress = RewTerm(func=wall_motion_component, weight=3.0, params={"component": "progress"})  # 响应阶段机身沿 +X 的净位移
    cfg.rewards.wall_response_clear = RewTerm(func=wall_motion_component, weight=10.0, params={"component": "clear"})  # 轮子首次越到墙远侧面时给分
    cfg.rewards.wall_response_slip = RewTerm(func=wall_motion_component, weight=-3.0, params={"component": "slip"})  # 墙/地接触点切向滑移惩罚
    cfg.rewards.wall_response_collision = RewTerm(func=wall_motion_component, weight=-0.15, params={"component": "collision"})  # 机身撞墙且接触力超阈值时扣分
    cfg.rewards.wall_response_recovery = RewTerm(func=wall_landing_recovery, weight=-40.0)  # 落地恢复期间按角速度超限程度连续扣分


@configclass
class ATDogDogW1WallEnvCfg(ATDogDogW1FlatEnvCfg):
    """混合平地横移、转向与单面正向越墙回合。"""

    # 场地参数统一在这里修改，单位 m；重启训练/创建环境后生效。
    arena_grid = 3         # 3x3 共 9 个场地
    arena_size = 4.0       # 围墙内侧净空边长
    arena_gap = 2.0        # 相邻空地之间的净距，单位 m
    wall_wheel_radius = 0.0765
    wall_episode_fraction = 0.50
    flat_lateral_fraction = 0.13
    flat_turn_fraction = 0.13
    flat_roll_fraction = 0.14  # 剩余 10% 为零速度指令
    flat_lateral_speed_range = (0.15, 0.45)  # m/s
    flat_turn_speed_range = (0.35, 1.0)  # rad/s
    wall_climb_speed_range = (0.12, 0.30)
    wall_speed_soft_margin = 0.10  # m/s，相对当前 vx 指令的免罚余量
    wall_speed_failure_margin = 0.35  # m/s，超过该余量当步终止墙回合
    wall_braking_distance = 1.2  # m，进墙减速区加长，配合 commands.py 的平方 ramp
    wall_recovery_distance = 0.30
    wall_landing_speed = 0.1  # m/s，四轮落地后继续向远侧行走
    wall_height = 0.31  # m，课程第一步：先学会低速抬轮搭顶，再回到 0.24/0.30
    wall_height_jitter = 0.02  # m，逐回合墙顶高度随机化幅度
    wall_x_jitter = 0.05       # m，逐回合墙中心 x 随机化幅度
    wall_friction_range = (0.6, 1.0)  # 墙体静/动摩擦随机化范围
    wall_thickness = 0.08  # 墙体厚度
    wall_base_margin = 0.12 # 越墙成功所需的机身越过墙面距离（放宽以提高成功率）
    wall_x = 2.04          # +X 墙中心，__post_init__ 会重算
    wall_length = 4.16     # 单面墙长度，__post_init__ 会重算

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 18.

        half_size = self.arena_size / 2
        outer_size = self.arena_size + 2 * self.wall_thickness
        self.wall_x = half_size + self.wall_thickness / 2
        self.wall_length = outer_size
        self.scene.num_envs = self.arena_grid ** 2
        # env_spacing 是世界原点间距；空地间距 = spacing - arena_size。
        self.scene.env_spacing = self.arena_size + self.arena_gap

        def make_wall(name, size, pos):
            return RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.CuboidCfg(
                    size=size,
                    activate_contact_sensors=True,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=100.),
                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=1.),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.55, .35, .15)),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
            )

        z = self.wall_height / 2
        along_y = (self.wall_thickness, outer_size, self.wall_height)
        self.scene.WallFront = make_wall("WallFront", along_y, (self.wall_x, 0., z))
        self.events.randomize_wall_material = EventTerm(
            func=randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("WallFront"),
                "static_friction_range": self.wall_friction_range,
                "dynamic_friction_range": self.wall_friction_range,
                "restitution_range": (0.0, 0.0),
                "num_buckets": 32,
                "make_consistent": True,
            },
        )
        self.observations.critic.wheel_contact_forces = ObsTerm(
            func=wheel_contact_forces, scale=.01, clip=(-500., 500.),
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[
                "FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)},
        )

        wall_paths = ["{ENV_REGEX_NS}/WallFront"]
        for body in ("FL_thigh", "FL_calf", "FL_foot", "FR_thigh", "FR_calf", "FR_foot", "RL_foot", "RR_foot", "base"):
            setattr(self.scene, "wall_contact_" + body, ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + body,
                update_period=0.0, history_length=1,
                filter_prim_paths_expr=wall_paths,
            ))
        command = self.commands.base_velocity
        command.class_type = DogW1WallVelocityCommand
        command.heading_command = True
        command.heading_control_stiffness = 1.
        command.rel_heading_envs = 1.
        command.rel_standing_envs = 0.
        command.resampling_time_range = (self.episode_length_s + 1., self.episode_length_s + 1.)
        command.ranges.lin_vel_x = (0.30, 0.70)
        command.ranges.lin_vel_y = (0., 0.)
        command.ranges.ang_vel_z = (-.4, .4)
        command.ranges.heading = (0., 0.)
        self.events.randomize_reset_base.params["pose_range"] = {
            "x": (-.02, .02), "y": (-.02, .02), "z": (0., .01),
            "roll": (-.03, .03), "pitch": (-.03, .03), "yaw": (-.03, .03),
        }
        # Wall uses a gentler persistent wrench than the Flat deployment range; timed kicks stay off.
        self.events.randomize_apply_external_force_torque = EventTerm(
            func=apply_external_force_torque,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=[self.base_link_name]),
                "force_range": (-5.0, 5.0),
                "torque_range": (-5.0, 5.0),
            },
        )
        self.events.randomize_push_robot = None
        # Rebuild all reward terms from Wall's own recipe, discarding Flat mutations.
        self.rewards = ATDogDogW1RewardsCfg()
        wall_configure_rewards(self)
        # Allow brief base-wall contact to trigger response; sustained pushing fails.
        # Non-wheel contact penalties remain. Tilt and response timeout still terminate.
        self.terminations.illegal_contact = None
        self.terminations.wall_overspeed = DoneTerm(func=wall_overspeed, params={
            "command_name": "base_velocity", "margin": self.wall_speed_failure_margin,
        })
        self.terminations.wall_response_failed = DoneTerm(func=wall_response_failed)
        self.terminations.bad_orientation.params["limit_angle"] = 1.4
        self.terminations.wall_success = DoneTerm(func=wall_success)
        self.terminations.wall_out_of_lane = DoneTerm(func=WallOutOfLane, params={
            "half_width": half_size - 0.3,
            "min_x": -half_size + 0.1,
            # 必须大于越墙成功判定所需的 base.x：wall_x + 厚度/2 + base_margin。
            "max_x": (self.wall_x + self.wall_thickness / 2
                      + self.wall_base_margin + 1.0),
        })
        self.disable_zero_weight_rewards()
