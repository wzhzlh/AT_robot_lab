# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Mixed curriculum environment config for dog_w1 (flat, slope, sand, stairs, tires, wall)."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.assets.atdog import AT_DOG_W1_CFG
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
    RewardsCfg,
)

from .actions import DogW1PlannedJointPositionActionCfg, DogW1WheelVelocityActionCfg
from .mixed_rewards import (
    MixedVelocityCommand,
    mixed_tile_exit,
    mixed_crossing_progress,
    mixed_step_wheel_cost,
    WHEEL_GROUND_SENSOR_ORDER,
    mixed_flat_wheel_support,
    mixed_obstacle_wheel_rolling,
    mixed_standing_posture,
    mixed_targeted_leg_lift,
    terrain_levels_mixed,
)
from .mixed_terrain import DOG_W1_MIXED_TERRAIN_CFG
from .observations import dog_w1_joint_pos_scale, dog_w1_joint_vel_scale, joint_pos_rel_without_wheel
from .phase_observations import DogW1Phase
from .rewards import (
    PhaseContactReward,
    PhaseSwingClearance,
    base_height_above_support_l2,
    lateral_velocity_error,
    standing_base_velocity,
    standing_contact,
    stationary_wheel_velocity,
    wheel_ground_slip,
)


def mixed_phase_term():
    return ObsTerm(
        func=DogW1Phase,
        params={
            "command_name": "base_velocity",
            "cycle_time": 0.5,
            "stop_cycle_time": 0.5,
            "stop_duration": 0.5,
            "translation_threshold": 0.05,
            "yaw_threshold": 0.05,
        },
        clip=(-1.0, 1.0),
        scale=1.0,
    )


@configclass
class ATDogDogW1MixedPolicyCfg(ObsGroup):
    """59-dim blind proprioceptive policy observation (identical to Flat/Stairs/Tires)."""

    phase = mixed_phase_term()
    base_ang_vel = ObservationsCfg.PolicyCfg().base_ang_vel
    projected_gravity = ObservationsCfg.PolicyCfg().projected_gravity
    velocity_commands = ObservationsCfg.PolicyCfg().velocity_commands
    joint_pos = ObservationsCfg.PolicyCfg().joint_pos
    joint_vel = ObservationsCfg.PolicyCfg().joint_vel
    actions = ObservationsCfg.PolicyCfg().actions
    enable_corruption = True
    concatenate_terms = True


@configclass
class ATDogDogW1MixedCriticCfg(ObsGroup):
    """保持 Stairs 的 62 维输入，地形与接触只参与奖励。"""

    base_lin_vel = ObservationsCfg.CriticCfg().base_lin_vel
    base_ang_vel = ObservationsCfg.CriticCfg().base_ang_vel
    projected_gravity = ObservationsCfg.CriticCfg().projected_gravity
    velocity_commands = ObservationsCfg.CriticCfg().velocity_commands
    joint_pos = ObservationsCfg.CriticCfg().joint_pos
    joint_vel = ObservationsCfg.CriticCfg().joint_vel
    actions = ObservationsCfg.CriticCfg().actions
    phase = mixed_phase_term()
    enable_corruption = False
    concatenate_terms = True


def mixed_configure_observations(cfg):
    cfg.observations.policy = ATDogDogW1MixedPolicyCfg()
    cfg.observations.critic = ATDogDogW1MixedCriticCfg()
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


@configclass
class ATDogDogW1MixedActionsCfg(ActionsCfg):
    joint_pos = DogW1PlannedJointPositionActionCfg(
        asset_name="robot", joint_names=[""], scale=0.25, use_default_offset=True, clip=None, preserve_order=True
    )
    joint_vel = DogW1WheelVelocityActionCfg(
        asset_name="robot", joint_names=[""], scale=5.0, use_default_offset=True, clip=None, preserve_order=True
    )


@configclass
class ATDogDogW1MixedRewardsCfg(RewardsCfg):
    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )
    joint_torques_wheel_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )


def mixed_configure_rewards(cfg):
    rewards = cfg.rewards
    phase_params = cfg.observations.policy.phase.params
    ordered_feet_fl_first = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    ordered_feet_fr_first = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]

    # --- 终止与机身姿态（兼顾平地稳定与高墙/台阶俯仰） ---
    rewards.is_terminated.weight = -2.0
    rewards.lin_vel_z_l2.weight = -4.0
    rewards.ang_vel_xy_l2.weight = -5.0
    rewards.flat_orientation_l2.weight = -25.0
    rewards.upward.weight = 1.5
    rewards.body_lin_acc_l2.weight = -0.0002
    rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [cfg.base_link_name]

    # 基于支撑面的相对高度跟踪（兼容斜坡/台阶/轮胎/高墙）
    rewards.base_height_l2.func = base_height_above_support_l2
    rewards.base_height_l2.weight = -120.0
    rewards.base_height_l2.params = {
        "target_height": 0.36,
        "wheel_radius": 0.0765,
        "asset_cfg": SceneEntityCfg("robot", body_names=[cfg.base_link_name]),
        "wheel_cfg": SceneEntityCfg("robot", body_names=ordered_feet_fr_first, preserve_order=True),
        "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fr_first, preserve_order=True),
    }

    # --- 关节能耗与平滑（低轮力矩成本避免策略用抬腿代替轮滚） ---
    rewards.joint_torques_l2.weight = -2e-6
    rewards.joint_torques_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_torques_wheel_l2.weight = -0.02
    rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_vel_l2.weight = 0.0
    rewards.joint_vel_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_vel_wheel_l2.weight = -0.003
    rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_acc_l2.weight = -1.5e-5
    rewards.joint_acc_l2.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_acc_wheel_l2.weight = -5.0e-6
    rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_pos_limits.weight = -10.0
    rewards.joint_pos_limits.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.joint_vel_limits.weight = -4.0
    rewards.joint_vel_limits.params["asset_cfg"].joint_names = cfg.wheel_joint_names
    rewards.joint_power.weight = -2e-6
    rewards.joint_power.params["asset_cfg"].joint_names = cfg.leg_joint_names
    rewards.action_rate_l2.weight = -0.12

    # --- 接触安全与防打滑 ---
    rewards.undesired_contacts.weight = -24.0
    rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{cfg.foot_link_name}).*"]
    rewards.contact_forces.weight = -2e-5
    rewards.contact_forces.params["sensor_cfg"].body_names = [cfg.foot_link_name]
    rewards.feet_slide.weight = -4.0
    rewards.feet_slide.func = wheel_ground_slip
    rewards.feet_slide.params = {
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fl_first, preserve_order=True),
        "asset_cfg": SceneEntityCfg("robot", body_names=ordered_feet_fl_first, preserve_order=True),
        "wheel_radius": 0.0765,
    }

    # --- 速度跟踪主奖励 ---
    rewards.track_lin_vel_xy_exp.weight = 60.0
    rewards.track_ang_vel_z_exp.weight = 50.0
    rewards.lateral_velocity_error = RewTerm(
        func=lateral_velocity_error,
        weight=-15.0,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )

    # --- 规则1：平地直行靠轮滚、少抬腿；停机锁轮稳站 ---
    rewards.stand_still.weight = 0.0
    rewards.joint_pos_penalty.weight = 0.0
    rewards.wheel_vel_penalty.weight = 0.0
    rewards.wheel_vel_variance.weight = 0.0
    rewards.joint_mirror.weight = 0.0

    rewards.mixed_standing_posture = RewTerm(
        func=mixed_standing_posture,
        weight=-20.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.leg_joint_names, preserve_order=True),
            "command_name": phase_params["command_name"],
            "wheel_ground_sensors": WHEEL_GROUND_SENSOR_ORDER,
            "relief_threshold": 0.03,
            "translation_threshold": phase_params["translation_threshold"],
            "lateral_gait_threshold": 0.05,
            "yaw_threshold": phase_params["yaw_threshold"],
            "joint_vel_weight": 0.04,
        },
    )
    rewards.mixed_flat_wheel_support = RewTerm(
        func=mixed_flat_wheel_support,
        weight=-26.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fr_first, preserve_order=True),
            "wheel_ground_sensors": WHEEL_GROUND_SENSOR_ORDER,
            "command_name": phase_params["command_name"],
            "relief_threshold": 0.03,
            "lateral_gait_threshold": 0.05,
            "translation_threshold": phase_params["translation_threshold"],
            "yaw_threshold": phase_params["yaw_threshold"],
        },
    )
    rewards.wheel_vel_zero_cmd_l2.weight = -0.5
    rewards.wheel_vel_zero_cmd_l2.func = stationary_wheel_velocity
    rewards.wheel_vel_zero_cmd_l2.params = {
        "asset_cfg": SceneEntityCfg("robot", joint_names=cfg.wheel_joint_names, preserve_order=True),
        "command_name": phase_params["command_name"],
        "translation_threshold": phase_params["translation_threshold"],
        "yaw_threshold": phase_params["yaw_threshold"],
    }
    rewards.standing_base_velocity = RewTerm(
        func=standing_base_velocity,
        weight=-8.0,
        params={
            "command_name": phase_params["command_name"],
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    rewards.feet_contact_without_cmd.weight = 8.0
    rewards.feet_contact_without_cmd.func = standing_contact
    rewards.feet_contact_without_cmd.params = {
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fl_first, preserve_order=True),
        "command_name": phase_params["command_name"],
        "translation_threshold": phase_params["translation_threshold"],
        "yaw_threshold": phase_params["yaw_threshold"],
    }

    # --- 规则2：横移与转向走相位抬腿步态 ---
    rewards.feet_air_time.weight = 0.0
    rewards.feet_stumble.weight = 0.0
    rewards.feet_height.weight = 0.0
    rewards.feet_height_body.weight = 0.0
    rewards.feet_gait.weight = 0.0
    rewards.feet_air_time_variance.weight = 0.0

    rewards.feet_contact.func = PhaseContactReward
    rewards.feet_contact.weight = 14.0
    rewards.feet_contact.params = {
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fl_first, preserve_order=True),
        "command_name": phase_params["command_name"],
        "cycle_time": phase_params["cycle_time"],
        "stop_cycle_time": phase_params["stop_cycle_time"],
        "stop_duration": phase_params["stop_duration"],
        "translation_threshold": phase_params["translation_threshold"],
        "yaw_threshold": phase_params["yaw_threshold"],
        "stance_ratio": 0.55,
        "phase_offset": 0.5,
        "contact_smoothing": 0.07,
        "centered": True,
        "lateral_gait_threshold": 0.05,
        "reward_rolling_support": False,
    }
    rewards.phase_swing_clearance = RewTerm(
        func=PhaseSwingClearance,
        weight=-180.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=ordered_feet_fl_first, preserve_order=True),
            "command_name": phase_params["command_name"],
            "cycle_time": phase_params["cycle_time"],
            "stop_cycle_time": phase_params["stop_cycle_time"],
            "stop_duration": phase_params["stop_duration"],
            "translation_threshold": phase_params["translation_threshold"],
            "yaw_threshold": phase_params["yaw_threshold"],
            "stance_ratio": 0.55,
            "swing_height": 0.14,
            "foot_radius": 0.0765,
            "phase_offset": 0.5,
            "contact_smoothing": 0.07,
            "turn_height_bonus": 0.03,
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
            "lateral_gait_threshold": 0.05,
        },
    )

    # --- 规则3：遇障针对性抬腿（非全抬） + 过障轮子保持转动辅助 ---
    rewards.mixed_targeted_leg_lift = RewTerm(
        func=mixed_targeted_leg_lift,
        weight=23.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fr_first, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=ordered_feet_fr_first, preserve_order=True),
            "wheel_ground_sensors": WHEEL_GROUND_SENSOR_ORDER,
            "command_name": phase_params["command_name"],
            "wheel_radius": 0.0765,
            "relief_threshold": 0.03,
            "max_target_lift": 0.24,
            "rise_gain": 0.16,
            "translation_threshold": phase_params["translation_threshold"],
            "yaw_threshold": phase_params["yaw_threshold"],
        },
    )
    rewards.mixed_obstacle_wheel_rolling = RewTerm(
        func=mixed_obstacle_wheel_rolling,
        weight=16.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fr_first, preserve_order=True),
            "joint_cfg": SceneEntityCfg("robot", joint_names=cfg.wheel_joint_names, preserve_order=True),
            "wheel_ground_sensors": WHEEL_GROUND_SENSOR_ORDER,
            "command_name": phase_params["command_name"],
            "wheel_radius": 0.0765,
            "relief_threshold": 0.03,
            "translation_threshold": phase_params["translation_threshold"],
            "yaw_threshold": phase_params["yaw_threshold"],
        },
    )

    # 站宽引导
    rewards.mixed_clear_rolling = RewTerm(
        func=mixed_obstacle_wheel_rolling, weight=9.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fr_first, preserve_order=True),
            "joint_cfg": SceneEntityCfg("robot", joint_names=cfg.wheel_joint_names, preserve_order=True),
            "on_obstacle": False,
        },
    )
    rewards.mixed_step_wheel_cost = RewTerm(
        func=mixed_step_wheel_cost, weight=-16.0,
        params={"joint_cfg": SceneEntityCfg("robot", joint_names=cfg.wheel_joint_names, preserve_order=True)},
    )
    rewards.mixed_crossing_progress = RewTerm(
        func=mixed_crossing_progress, weight=12.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=ordered_feet_fr_first, preserve_order=True)},
    )
    rewards.feet_distance_y_exp.weight = 10.0
    rewards.feet_distance_y_exp.params = {
        "stance_width": 0.44,
        "std": 0.18,
        "asset_cfg": SceneEntityCfg("robot", body_names=ordered_feet_fl_first, preserve_order=True),
    }


@configclass
class ATDogDogW1MixedEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Mixed curriculum environment combining flat, slope, sand, stairs, tires, and wall."""

    him_clean_critic = True
    wheel_ground_sensors = WHEEL_GROUND_SENSOR_ORDER
    phase_only_when_stepping = True
    actions: ATDogDogW1MixedActionsCfg = ATDogDogW1MixedActionsCfg()
    rewards: ATDogDogW1MixedRewardsCfg = ATDogDogW1MixedRewardsCfg()

    base_link_name = "base"
    foot_link_name = ".*_foot"

    # fmt: off
    leg_joint_names = [
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    ]
    wheel_joint_names = [
        "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
    ]
    joint_names = leg_joint_names + wheel_joint_names
    # fmt: on

    def __post_init__(self):
        super().__post_init__()

        self.episode_length_s = 16.0

        # ------------------------------Scene & Sensors------------------------------
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = DOG_W1_MIXED_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 1

        self.scene.robot = AT_DOG_W1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        for name, drive in self.scene.robot.actuators.items():
            drive.effort_limit_sim = 18.0
            if name != "wheels":
                drive.effort_limit = 18.0

        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # 为 4 个轮子各挂一个局部高程扫描器，用于遇障针对性抬腿门控
        for sensor, wheel in zip(self.wheel_ground_sensors, self.wheel_joint_names):
            scanner = self.scene.height_scanner_base.replace(
                prim_path="{ENV_REGEX_NS}/Robot/" + wheel.removesuffix("_joint"),
                ray_alignment="yaw",
                pattern_cfg=self.scene.height_scanner_base.pattern_cfg.replace(size=(0.32, 0.12), resolution=0.04, ordering="yx"),
                update_period=self.decimation * self.sim.dt,
            )
            setattr(self.scene, sensor, scanner)

        # ------------------------------Observations------------------------------
        mixed_configure_observations(self)

        # ------------------------------Commands------------------------------
        self.commands.base_velocity.class_type = MixedVelocityCommand
        self.commands.base_velocity.rel_standing_envs = 0.10
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (17.0, 17.0)
        self.commands.base_velocity.debug_vis = False
        self.terminations.tile_exit = DoneTerm(func=mixed_tile_exit, time_out=True)
        for key in ("command_name", "translation_threshold", "yaw_threshold"):
            setattr(self.actions.joint_vel, key, self.observations.policy.phase.params[key])

        # ------------------------------Actions------------------------------
        self.actions.joint_pos.scale = dog_w1_joint_pos_scale()
        self.actions.joint_vel.scale = dog_w1_joint_vel_scale()
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # ------------------------------Events------------------------------
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.02),
                "roll": (-0.15, 0.15), "pitch": (-0.15, 0.15), "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        }
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-10.0, 10.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)
        self.events.randomize_push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(15.0, 20.0),
            params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
        )
        self.events.randomize_rigid_body_material.params["asset_cfg"].body_names = [self.foot_link_name]
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.5, 2.0)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.4, 1.8)

        # ------------------------------Rewards------------------------------
        mixed_configure_rewards(self)
        self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact.params["sensor_cfg"].body_names = [self.base_link_name]
        self.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.2})

        # ------------------------------Curriculums------------------------------
        self.curriculum.terrain_levels.func = terrain_levels_mixed
        self.curriculum.command_levels = None
