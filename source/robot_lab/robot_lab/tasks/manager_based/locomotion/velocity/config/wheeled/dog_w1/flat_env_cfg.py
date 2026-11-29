# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.utils import configclass
import isaaclab.terrains as terrain_gen

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
    ObservationsCfg,
)

##
# Pre-defined configs
##
from robot_lab.assets.atdog import AT_DOG_W1_CFG  # isort: skip
from .rewards import standing_joint_velocity, standing_posture, standing_base_velocity, zero_command_standing_joint
from .actions import DogW1WheelVelocityActionCfg
from .commands import STOP_COMMAND_PARAMS, DogW1FlatVelocityCommand, DogW1VelocityCommand
from .observations import dog_w1_joint_pos_scale, dog_w1_joint_vel_scale, joint_pos_rel_without_wheel
from .rewards import (
    lateral_velocity_error,
    standing_contact,
    stationary_wheel_velocity,
    stepping_air_time,
    stepping_wheel_differential,
    wheel_ground_slip,
    wheel_support,
)


@configclass
class ATDogDogW1FlatPolicyCfg(ObsGroup):
    # 57 values: angular velocity(3), gravity(3), commands(3),
    # joint positions(16, wheel angles masked), joint velocities(16), actions(16).
    base_ang_vel = ObservationsCfg.PolicyCfg().base_ang_vel
    projected_gravity = ObservationsCfg.PolicyCfg().projected_gravity
    velocity_commands = ObservationsCfg.PolicyCfg().velocity_commands
    joint_pos = ObservationsCfg.PolicyCfg().joint_pos
    joint_vel = ObservationsCfg.PolicyCfg().joint_vel
    actions = ObservationsCfg.PolicyCfg().actions
    enable_corruption = True
    concatenate_terms = True


@configclass
class ATDogDogW1FlatCriticCfg(ObsGroup):
    # 60 values: privileged base velocity(3), then the policy terms.
    base_lin_vel = ObservationsCfg.CriticCfg().base_lin_vel
    base_ang_vel = ObservationsCfg.CriticCfg().base_ang_vel
    projected_gravity = ObservationsCfg.CriticCfg().projected_gravity
    velocity_commands = ObservationsCfg.CriticCfg().velocity_commands
    joint_pos = ObservationsCfg.CriticCfg().joint_pos
    joint_vel = ObservationsCfg.CriticCfg().joint_vel
    actions = ObservationsCfg.CriticCfg().actions
    enable_corruption = False
    concatenate_terms = True


def flat_configure_observations(cfg):
    cfg.observations.policy = ATDogDogW1FlatPolicyCfg()
    cfg.observations.critic = ATDogDogW1FlatCriticCfg()
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.base_ang_vel.scale = 0.25
        group.joint_pos.scale = 1.0
        group.joint_vel.scale = 0.05
        group.joint_pos.func = joint_pos_rel_without_wheel
        group.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=cfg.wheel_joint_names, preserve_order=True,
        )
        for name in ("joint_pos", "joint_vel"):
            group_term = getattr(group, name)
            group_term.params["asset_cfg"].joint_names = cfg.joint_names
            group_term.params["asset_cfg"].preserve_order = True


def flat_configure_task_reward_values(cfg):
    """平地任务奖励权重：策略调参的基准配方。"""
    rewards = cfg.rewards

    # --- 终止与机身姿态：先保证不摔倒、不弹跳、不过度倾斜 ---
    rewards.is_terminated.weight = -2.0  # 提前终止固定罚，避免策略故意摔倒重开
    rewards.lin_vel_z_l2.weight = -6.0  # 抑制机身 z 向跳动
    rewards.ang_vel_xy_l2.weight = -10.0  # 抑制 roll/pitch 角速度，减少点头与侧翻
    rewards.flat_orientation_l2.weight = -200.0  # 机身偏离水平越强，惩罚越大（防止前低后高）
    rewards.base_height_l2.weight = -500.0  # 强高度跟踪，目标 0.36m
    rewards.base_height_l2.params["target_height"] = 0.36
    rewards.base_height_l2.params["asset_cfg"].body_names = [cfg.base_link_name]
    rewards.body_lin_acc_l2.weight = -0.0002  # 轻微抑制机身线加速度抖动
    rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [cfg.base_link_name]

    # --- 能耗与平滑：腿关节保留摆动幅度，轮关节只做轻约束 ---
    rewards.joint_torques_l2.weight = -2e-6  # 腿力矩成本，量级极小以免压制摆动
    rewards.joint_torques_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_torques_wheel_l2.weight = -0.35  # 保留轮力矩惩罚，减轻对正常滚行驱动的限制
    rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_vel_l2.weight = 0.0  # 腿速惩罚关闭，摆腿需要快速响应
    rewards.joint_vel_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_vel_wheel_l2.weight = -0.001 # 轻微轮速惩罚，不阻碍速度跟踪
    rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_acc_l2.weight = -1.5e-5  # 腿加速度 L2，动作更平滑易部署
    rewards.joint_acc_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_acc_wheel_l2.weight = -2.5e-6  # 轮加速度 L2，抑制轮速突变
    rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_pos_limits.weight = -5.0  # 靠近关节限位时强惩罚
    rewards.joint_pos_limits.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_vel_limits.weight = -4.0  # 轮速超限惩罚
    rewards.joint_vel_limits.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_power.weight = -2e-6  # 机械功率成本，控制发热
    rewards.joint_power.params["asset_cfg"].joint_names = cfg.leg_joint_names

    # --- 站立与姿态正则 ---
    rewards.stand_still.weight = 0.0  # 由 standing_joint_motion / standing_posture 分别约束
    rewards.stand_still.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_pos_penalty.weight = -2.0  # 保留轻姿态正则，给受扰后的调整留空间
    rewards.joint_pos_penalty.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.wheel_vel_penalty.weight = 0.0  # 通用轮速惩罚关闭，交给零命令专用项
    rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.wheel_vel_zero_cmd_l2.weight = -30.0  # 零命令时惩罚轮速，配合 parking brake 站稳
    rewards.wheel_vel_zero_cmd_l2.func = stationary_wheel_velocity
    rewards.wheel_vel_zero_cmd_l2.params = {
        "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.wheel_joint_names, preserve_order=True),
        **STOP_COMMAND_PARAMS,
    }
    rewards.wheel_vel_variance = RewTerm(
        func=stepping_wheel_differential,
        weight=-80.0,  # 横移和转向时抑制轮子差速，允许轮子一起向前或向后转
        params={
            "command_name": STOP_COMMAND_PARAMS["command_name"],
            "asset_cfg": SceneEntityCfg("robot", body_names=[cfg.foot_link_name]),
            "wheel_radius": 0.0865,
            "lateral_gait_threshold": 0.05,
            "yaw_threshold": STOP_COMMAND_PARAMS["yaw_threshold"],
        },
    )
    rewards.joint_mirror.weight = 0.0  # 不强制镜像，允许侧向步态
    rewards.joint_mirror.params["mirror_joints"] = [
        ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
        ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
    ]

    # Dog2 distance_y convention requires FL, FR, RL, RR (+Y,-Y,+Y,-Y).
    # Nominal dog_w1 wheel centers are y ~= +/-0.22 m (not dog2 calf origins).
    rewards.feet_distance_y_exp.weight = 20.0
    rewards.feet_distance_y_exp.params = {
        "stance_width": 0.44, "std": 0.18,
        "asset_cfg": SceneEntityCfg(
            "robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        ),
    }

    # --- 动作平滑与接触安全 ---
    rewards.action_rate_l2.weight = -1.0  # 抑制相邻动作突变，降低部署抖动
    rewards.undesired_contacts.weight = -15.0  # 非足端接触强惩罚
    rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{cfg.foot_link_name}).*"]
    rewards.contact_forces.weight = -1.5e-5  # 足端落地冲击惩罚
    rewards.contact_forces.params["sensor_cfg"].body_names = [cfg.foot_link_name]

    # --- 速度跟踪：主任务奖励，权重最高 ---
    rewards.track_lin_vel_xy_exp.weight = 70.0  # xy 线速度跟踪主奖励
    rewards.track_ang_vel_z_exp.weight = 60.0  # 保留转向跟踪，给横移更多训练权重

    # --- 轮端接触和落地奖励 ---
    rewards.feet_air_time.func = stepping_air_time
    rewards.feet_air_time.weight = 60.0  # 只在横移或转向时按实测腾空时间给分
    rewards.feet_air_time.params["lateral_gait_threshold"] = 0.05
    rewards.feet_air_time.params["yaw_threshold"] = STOP_COMMAND_PARAMS["yaw_threshold"]
    rewards.feet_air_time.params["threshold"] = 0.35
    rewards.feet_air_time.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_contact_without_cmd.weight = 10.0  # 零命令时鼓励四轮支撑
    rewards.feet_stumble.weight = 0.0  # 绊脚项关闭
    rewards.feet_stumble.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_slide.weight = -5.0  # 轮底滑移惩罚，按接触门控
    rewards.feet_slide.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_slide.params["asset_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_height.weight = -0.0  # 关闭世界坐标绝对足高约束
    rewards.feet_height.params["target_height"] = 0.07
    rewards.feet_height.params["asset_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_height_body.weight = -0.0  # 相对机身足高项关闭
    rewards.feet_height_body.params["target_height"] = -0.29
    rewards.feet_height_body.params["asset_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_gait.weight = 0.0  # 平地滚动无需对角腿同步
    rewards.feet_gait.params["synced_feet_pair_names"] = (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot"))
    rewards.feet_air_time_variance.weight = 0.0  # 腾空方差项关闭
    rewards.feet_air_time_variance.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.upward.weight = 10.0  # 保持机身朝上


def flat_configure_rewards(cfg):
    """组装本任务的接触、滑移和专用奖励。"""
    flat_configure_task_reward_values(cfg)

    cfg.rewards.lateral_velocity_error = RewTerm(
        func=lateral_velocity_error, weight=-65.0,  # 横移偏差越大扣分越多，帮助策略学会跟随左右指令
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
        "wheel_radius": 0.0865,
    }

    steady_leg_params = {
        "command_name": STOP_COMMAND_PARAMS["command_name"],
        "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.leg_joint_names),
        "lateral_gait_threshold": 0.05,
        "yaw_threshold": STOP_COMMAND_PARAMS["yaw_threshold"],
    }
    # 停车和纯前后滚动时稳住腿，横移和转向时允许摆腿。
    cfg.rewards.standing_joint_motion = RewTerm(
        func=standing_joint_velocity, weight=-1.5, params=dict(steady_leg_params),
    )
    cfg.rewards.standing_posture = RewTerm(
        func=standing_posture, weight=-15.0, params=dict(steady_leg_params),
    )
    # 严格零指令（前后/横移/偏航都在阈值内）时，额外把腿关节拉回站立关节角，
    # 保证停车后能恢复标称站姿，而不是停在受扰后的任意姿态。
    cfg.rewards.zero_cmd_standing_joint = RewTerm(
        func=zero_command_standing_joint, weight=-12.0,
        params={
            "command_name": STOP_COMMAND_PARAMS["command_name"],
            "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.leg_joint_names),
            "translation_threshold": STOP_COMMAND_PARAMS["translation_threshold"],
            "yaw_threshold": STOP_COMMAND_PARAMS["yaw_threshold"],
        },
    )
    cfg.rewards.standing_base_velocity = RewTerm(
        func=standing_base_velocity, weight=-4.0,  # 停车后减小机身漂移和晃动
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )

    cfg.rewards.feet_contact = RewTerm(
        func=wheel_support,
        weight=5.0,
        params={
            **STOP_COMMAND_PARAMS,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[cfg.foot_link_name]),
            "support_wheels": 4,
            "straight_only": True,
        },
    )
    cfg.rewards.feet_contact_without_cmd.func = standing_contact
    cfg.rewards.feet_contact_without_cmd.params = {
        **STOP_COMMAND_PARAMS,
        "sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        ),
    }


@configclass
class ATDogDogW1ActionsCfg(ActionsCfg):
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[""], scale=0.25, use_default_offset=True, clip=None, preserve_order=True
    )

    joint_vel = DogW1WheelVelocityActionCfg(
        asset_name="robot", joint_names=[""], scale=5.0, use_default_offset=True, clip=None, preserve_order=True
    )


@configclass
class ATDogDogW1RewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""

    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )

    joint_torques_wheel_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )


@configclass
class ATDogDogW1FlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    # HIM teacher uses clean privileged observations and metadata-derived slices.
    him_clean_critic = True
    actions: ATDogDogW1ActionsCfg = ATDogDogW1ActionsCfg()
    rewards: ATDogDogW1RewardsCfg = ATDogDogW1RewardsCfg()

    # 机身主刚体名称，用于:
    # 1) 传感器挂载（高度扫描器）
    # 2) 质量/质心/外力随机化时筛选 body
    # 3) 与 base 相关奖励项的 body 指定
    base_link_name = "base"
    # 轮足末端 body，用于接触相关奖励/惩罚筛选
    foot_link_name = ".*_foot"

    # fmt: off
    # 腿部关节顺序与动作/观测向量顺序保持一致，避免策略输入输出错位
    leg_joint_names = [
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    ]
    # 轮关节集合（速度控制）
    wheel_joint_names = [
        "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
    ]
    # 全关节集合（观测使用）
    joint_names = leg_joint_names + wheel_joint_names
    # fmt: on

    def __post_init__(self):
        # 先继承父类默认配置，再按 ATDog 轮式粗糙地形任务覆写
        super().__post_init__()

        # ------------------------------Scene 场景与传感器------------------------------
        # 指定机器人资产，并放置到每个并行环境的 Robot prim 下
        self.scene.robot = AT_DOG_W1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 将高度扫描器挂到机身 base 上，保证地形感知参考系一致
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # ------------------------------Observations------------------------------
        flat_configure_observations(self)
        self.commands.base_velocity.class_type = DogW1VelocityCommand
        for key in ("command_name", "translation_threshold", "yaw_threshold"):
            setattr(self.actions.joint_vel, key, STOP_COMMAND_PARAMS[key])

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.curriculum.terrain_levels = None
        self.rewards.base_height_l2.params["sensor_cfg"] = None

        # ------------------------------Actions------------------------------
        # 动作缩放:
        # - 髋关节幅度更小(0.125)，减少横摆过猛导致的不稳定
        # - 其余腿关节幅度 0.25，保留足够摆动能力
        self.actions.joint_pos.scale = dog_w1_joint_pos_scale()
        # 轮关节速度动作缩放
        self.actions.joint_vel.scale = dog_w1_joint_vel_scale()
        # 动作裁剪区间（非常宽），主要作为安全兜底防止异常值爆炸
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        # 腿关节走位置控制，轮关节走速度控制
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # ------------------------------Events------------------------------
        # reset 时随机化机身位姿与速度:
        # - pose_range: 初始位置/姿态扰动范围
        # - velocity_range: 初始线速度/角速度扰动范围
        # 目的: 提升鲁棒性，减少对单一起始状态过拟合
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.03, 0.03),
                "y": (-0.03, 0.03),
                "z": (0.0, 0.02),
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-0.1, 0.1),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }

        # 仅随机化 base 的质量
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        # 随机化除 base 外其他刚体质量（负向前瞻正则: 不匹配 base）
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        # 仅随机化 base 质心位置
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        # 外力/外力矩扰动施加到 base，模拟推搡/干扰
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]

        # Flat baseline: learn the gait before strong deployment randomization.
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01),
        }
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.9, 1.1)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.9, 1.1)
        # Inherit the common reset wrench: each force axis +/-10 N and
        # torque axis +/-10 Nm, applied only to base (selected above).
        # Mild recovery training, modeled on dog2 FlatDomainRand's push stage.
        self.events.randomize_push_robot = EventTerm(
            func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(15.0, 20.0),
            params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
        )
        self.commands.base_velocity.rel_standing_envs = 0.15

        # ------------------------------Rewards------------------------------
        # 奖励权重在本文件对应的 *_configure_task_reward_values 中逐项标注
        flat_configure_rewards(self)

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "ATDogDogW1FlatEnvCfg":
            self.commands.base_velocity.class_type = DogW1FlatVelocityCommand
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        # self.terminations.illegal_contact.params["sensor_cfg"].body_names = [self.base_link_name, ".*_hip"]
        self.terminations.illegal_contact.params["sensor_cfg"].body_names = [self.base_link_name]
        self.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})

        # ------------------------------Curriculums------------------------------
        # self.curriculum.command_levels.params["range_multiplier"] = (0.2, 1.0)
        self.curriculum.command_levels = None

        # ------------------------------Commands------------------------------
        # self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 1.5)
        # self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        # self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
