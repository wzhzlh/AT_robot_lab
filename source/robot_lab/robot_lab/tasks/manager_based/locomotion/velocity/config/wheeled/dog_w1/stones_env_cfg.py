"""DogW1 梅花桩教师任务，平地回合练习滚动、横移和转向。"""

from isaaclab.managers import ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from .rewards import base_height_above_support_l2
from .rough_env_cfg import ATDogDogW1RoughEnvCfg
from .stones_layout import END_X, FLOOR_Z, HEIGHT, LENGTH, PLATFORM_SIZE, STONE_XY, SUPPORTS, elevation_contract
from .stones_goals import DogW1StonesVelocityCommand, goal_hold_reward, stone_success_reward, stones_goal_reached
from .stones_observations import FootPlan, FullElevation, LocalElevation, MapPose, StoneCenters
from .stones_rewards import (
    FlatPhaseContact, FlatSwingClearance, base_contact_penalty, base_contact_recovery,
    flat_rolling_progress, flat_standing_contact,
    floor_contact, foothold_approach, foothold_trajectory, lane_keeping,
    stone_landing, stone_milestone, stone_progress, stone_stall, support_loss, waypoint_reward, wheel_edge_fraction,
    stone_overspeed, stone_backward_motion, stone_lateral_motion, stone_lane_deviation,
)
from .tires_traversal import tire_rolling_progress


from .flat_env_cfg import (
    ATDogDogW1ActionsCfg,
    ATDogDogW1FlatEnvCfg,
    flat_configure_dog_w1_phase_swing_reward,
)


def configure_map_observations(critic):
    critic.local_elevation = ObsTerm(func=LocalElevation)
    critic.full_elevation = ObsTerm(func=FullElevation)
    critic.stone_centers = ObsTerm(func=StoneCenters)
    critic.map_pose = ObsTerm(func=MapPose)
    critic.foot_plan = ObsTerm(func=FootPlan)


@configclass
class ATDogDogW1StonesFlatEnvCfg(ATDogDogW1FlatEnvCfg):
    stones_flat_pretraining = True
    stones_elevation_contract = elevation_contract()

    def __post_init__(self):
        super().__post_init__()
        configure_map_observations(self.observations.critic)
        self.commands.base_velocity.debug_vis = False


@configclass
class ATDogDogW1StonesEnvCfg(ATDogDogW1RoughEnvCfg):
    # 继承 Rough 配置会默认恢复成普通 JointPositionAction；桩任务显式绑定
    # 带规划器的腿部动作项，否则 single-leg 规划及足端保持代码不会被调用。
    actions: ATDogDogW1ActionsCfg = ATDogDogW1ActionsCfg()
    phase_only_when_stepping = True
    stones_elevation_contract = elevation_contract()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.env_spacing = 9.0
        self.scene.robot.init_state.pos = (0., 0., 0.35 + FLOOR_Z + HEIGHT)
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.num_envs = 512
        self.scene.height_scanner = None
        for index, (x, y, size) in enumerate(SUPPORTS):
            name = "start_platform" if index == 0 else (
                "end_platform" if index == len(SUPPORTS) - 1 else f"stone_{index}"
            )
            self.scene.__setattr__(name, RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                spawn=sim_utils.CuboidCfg(
                    size=(size, size, HEIGHT),
                    activate_contact_sensors=True,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.66, 0.24)),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, FLOOR_Z + HEIGHT / 2)),
            ))
        self.scene.stone_gap_floor = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/StoneGapFloor",
            spawn=sim_utils.CuboidCfg(
                size=(8.0, 8.0, 0.10),
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=1000.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.2)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=((LENGTH - PLATFORM_SIZE) / 2, 0.0, FLOOR_Z - 0.05)),
        )
        floor_sensor_names = []
        robot_body_names = [
            "base", "FL_hip", "FL_thigh", "FL_calf", "FL_foot", "FR_hip", "FR_thigh", "FR_calf", "FR_foot",
            "RL_hip", "RL_thigh", "RL_calf", "RL_foot", "RR_hip", "RR_thigh", "RR_calf", "RR_foot",
        ]
        for body_name in robot_body_names:
            sensor_name = "floor_contact_" + body_name
            setattr(self.scene, sensor_name, ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + body_name,
                update_period=0.0,
                history_length=1,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/StoneGapFloor"],
            ))
            floor_sensor_names.append(sensor_name)
        configure_map_observations(self.observations.critic)
        command = self.commands.base_velocity
        command.debug_vis = False
        # 桩组早期训练从确定的三点以上支撑开始，避免 reset 随机外力在第一步掀起轮端。
        self.events.randomize_apply_external_force_torque.params["force_range"] = (0.0, 0.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (0.0, 0.0)
        # 先把桩任务的动力学随机化限制在较窄范围，避免同批环境的
        # 电机响应、机身质心和质量差异过大，造成部分机器人塌身或持续振荡。
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.8, 1.0)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.7, 0.9)
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.05)
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-0.25, 0.25)
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.9, 1.1)
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01),
        }
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.9, 1.1)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.9, 1.1)
        command.class_type = DogW1StonesVelocityCommand
        command.flat_velocity_ranges = {
            "lin_vel_x": tuple(command.ranges.lin_vel_x),
            "lin_vel_y": tuple(command.ranges.lin_vel_y),
            "ang_vel_z": tuple(command.ranges.ang_vel_z),
        }
        command.resampling_time_range = (self.episode_length_s + 1,) * 2
        command.ranges.lin_vel_x = (0.10, 0.30)
        command.stone_velocity_range = (0.385, 0.395)
        command.heading_command = False
        command.rel_heading_envs = command.rel_standing_envs = 0.0
        # 桩组允许后轮追赶及补偿小腿转动，平地组沿用原轮速动作范围。
        self.actions.joint_vel.stone_max_wheel_speed = 12.0
        self.actions.joint_vel.stone_wheel_residual_scale = 0.04
        # 轮腿共用参考轨迹，Actor 的有界残差同时调节摆动腿和支撑腿。
        self.actions.joint_pos.planner_single_leg = True
        # 规划摆动仍由足端 IK 主导，其余支撑腿保留少量 Teacher 残差，
        # 让热启动策略能调整重心并配合轮滚向前推进。
        self.actions.joint_pos.planner_support_action_scale = 0.10
        # 平地组保留标准 DogW1 的 x/y/yaw 指令范围，梅花桩组由命令类锁定为 +x。
        # 桩组在固定起点位姿出生；平地组由命令类放到独立空地并保留小幅随机航向。
        self.events.randomize_reset_base.params["pose_range"] = {
            "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
            "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (-0.15, 0.15),
        }
        # 全部桩任务轮端数据统一为 FL, FR, RL, RR，匹配足端计划索引。
        self.wheel_joint_names = ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"]
        self.wheel_body_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        wheels = self.wheel_body_names
        bodies = SceneEntityCfg("robot", body_names=wheels, preserve_order=True)
        contacts = SceneEntityCfg("contact_forces", body_names=wheels, preserve_order=True)
        plan_feet = SceneEntityCfg(
            "robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        )
        plan_contacts = SceneEntityCfg(
            "contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True,
        )
        sensors = []
        for wheel in wheels:
            name = "ground_" + wheel.split("_")[0]
            scanner = self.scene.height_scanner_base
            setattr(self.scene, name, scanner.replace(
                prim_path="{ENV_REGEX_NS}/Robot/" + wheel, ray_alignment="world",
                pattern_cfg=scanner.pattern_cfg.replace(size=(0.16, 0.16), resolution=0.04),
                update_period=self.decimation * self.sim.dt,
            ))
            sensors.append(name)
        # 航点事件奖励已关闭：中线航点只用于生成目标航向，不再单独给分。
        self.rewards.waypoint = RewTerm(func=waypoint_reward, weight=5.0)
        self.rewards.waypoint.weight = 0.0
        # 进度按路线总长 3.1 m 归一，并在奖励函数内受指令速度封顶，冲刺越过目标不会额外获益。
        self.rewards.stone_progress = RewTerm(
            func=stone_progress, weight=3200.0,
            params={"total_distance": END_X, "progress_limit": END_X},
        )
        # 机身相对两排桩中线的横向偏差，抑制绕桩走偏。
        self.rewards.lane_keeping = RewTerm(
            func=lane_keeping, weight=180.0, params={"lane_std": 0.18, "heading_std": 0.25},
        )
        # 有前进指令但最大推进距离连续停滞时按事件扣分，防止原地等待。
        # 回放里机器人原地踏步不出台，权重从 -40 提到 -70，让持续踏步比冒险前进更贵。
        self.rewards.stone_stall = RewTerm(
            func=stone_stall, weight=-35.0, params={"window_s": 1.5},
        )
        # 从桩组起步即约束超出速度指令的冲刺，线速度超指令 0.08 m/s 后平方扣分。
        self.rewards.stone_overspeed = RewTerm(
            func=stone_overspeed, weight=-600.0, params={"allowance": 0.08},
        )
        # 正向任务出现明显反向机身速度时立即给出代价，避免倒退出起点平台。
        self.rewards.stone_backward_motion = RewTerm(
            func=stone_backward_motion, weight=-400.0, params={"allowance": 0.08},
        )
        self.rewards.stone_lateral_motion = RewTerm(func=stone_lateral_motion, weight=-1250.0)
        self.rewards.stone_lane_deviation = RewTerm(func=stone_lane_deviation, weight=-2000.0)
        # 轮心到当前规划落点的距离势差（γΦ'−Φ），负责远距离引导；
        # 滚动与摆动均跟踪轮心轨迹，落桩由 stone_landing 负责。
        # 势差只提供低幅稠密引导，终点权重由进度和成功事件承担。
        self.rewards.foothold_approach = RewTerm(
            func=foothold_approach, weight=80.0,
            params={"asset_cfg": plan_feet, "contact_cfg": plan_contacts},
        )
        # 摆动中段三维轨迹误差平方。权重从 -100 降到 -30：
        # 回放显示抬到 apex 的空踏步本身就能拿分，过强的轨迹跟踪会把策略锁在“原地高抬腿”。
        self.rewards.foothold_trajectory = RewTerm(
            func=foothold_trajectory, weight=-30.0,
            params={"asset_cfg": plan_feet, "contact_cfg": plan_contacts},
        )
        # 落脚只用于局部塑形，降低它对终点推进账本的影响。
        self.rewards.stone_landing = RewTerm(
            func=stone_landing, weight=80.0,
            params={"asset_cfg": plan_feet, "contact_cfg": plan_contacts},
        )
        # 与演示中的 6/6 stones 进度一致，每根不同桩第一次有效落脚给一次序列里程碑奖励。
        self.rewards.stone_milestone = RewTerm(
            func=stone_milestone, weight=40.0,
            params={"asset_cfg": plan_feet, "contact_cfg": plan_contacts},
        )
        # 仅完全失去轮端支撑才惩罚，单轮短暂承重用于跨缝/后轮换步时不与推进相冲突。
        self.rewards.stone_support_loss = RewTerm(func=support_loss, weight=-35.0, params={"contact_cfg": plan_contacts})
        # 终点稳定窗口内的短时稠密奖励，成功本身由 stone_success 一次性给分。
        self.rewards.goal_hold = RewTerm(func=goal_hold_reward, weight=1000.0)
        # 四轮在终点平台支撑、低速、姿态稳定保持 0.30 s 的单次成功奖励。
        self.rewards.stone_success = RewTerm(func=stone_success_reward, weight=2400.0)
        # 触地失败：函数只返回布尔事件标志，权重除以环境步长 decimation*dt，
        # RewardManager 乘回 dt 后单次固定扣分，同时终止回合。
        # 有效失败扣分为 -300，全程归一化进度上限为 +800。
        self.rewards.floor_contact = RewTerm(
            func=floor_contact, weight=-1200.0 / (self.decimation * self.sim.dt),
            params={"sensor_names": floor_sensor_names, "threshold": 1.0, "grace_s": 0.12},
        )
        # 基础速度跟踪：桩组只收到 +x 速度指令，平地组保留 x/y/yaw 三轴。
        self.rewards.track_lin_vel_xy_exp.weight = 30.0
        # 航向跟踪：目标角速度由路线切向航点给出，与 lane_keeping 共用同一目标。
        self.rewards.track_ang_vel_z_exp.weight = 10.0
        # 垂直速度正则，抑制弹跳。
        self.rewards.lin_vel_z_l2.weight = -3.0
        # 机身姿态正则：不宜过强，否则会压制跨桩时必要的俯仰调整。
        self.rewards.flat_orientation_l2.weight = -30.0
        # 机身高度：目标 0.3065 m 是相对实际支撑轮的估计值，而不是世界零高。
        self.rewards.base_height_l2.weight = -60.0
        self.rewards.base_height_l2.func = base_height_above_support_l2
        self.rewards.base_height_l2.params = dict(target_height=0.3065, asset_cfg=SceneEntityCfg("robot"),
                                                  wheel_cfg=plan_feet, contact_sensor_cfg=plan_contacts)
        # 关节、动作与能耗正则，与 DogW1 平地任务保持一致。
        self.rewards.joint_pos_penalty.weight = -1.0
        self.rewards.action_rate_l2.weight = -2.5
        # 该项原累计惩罚远大于落脚与推进正项，会压制快速抬腿；保留平滑约束但降低六倍。
        self.rewards.joint_acc_l2.weight = -1.0e-5
        self.rewards.joint_torques_l2.weight = -0.005
        self.rewards.joint_pos_limits.weight = -5.0
        # 任意真终止的附加惩罚，避免策略主动寻求提前结束。
        self.rewards.is_terminated.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -3.0  # 滚转/俯仰角速度正则，抑制翻滚。
        # 非轮足刚体（base、髋、大腿、小腿）碰桩惩罚；轮足接触不属于该项。
        self.rewards.undesired_contacts.weight = -125.0
        self.rewards.contact_forces.weight = -1.5e-5
        # 只在轮接触支撑时惩罚切向滑移，摆动轮不受此项约束。
        # 桩面只有 0.20 m，接触期滑移难以完全避免，权重从 -5 降到 -2。
        self.rewards.feet_slide.weight = -2.0
        self.rewards.feet_stumble.weight = -1.0
        # 踩边比例只保留为日志指标：边缘接触由落点精度约束，不再单独塑形。
        self.rewards.feet_edge = RewTerm(func=wheel_edge_fraction, weight=-4.0,
                                         params={"sensor_cfg": contacts, "ground_sensors": sensors})
        self.rewards.feet_edge.weight = 0.0
        # 梅花桩组轮滚奖励倍率不超过平地的一半，避免与单足摆动规划冲突。
        self.rewards.rolling_progress = RewTerm(
            func=tire_rolling_progress, weight=120.0,
            params={"asset_cfg": bodies, "sensor_cfg": contacts, "command_name": "base_velocity",
                    "joint_cfg": SceneEntityCfg("robot", joint_names=self.wheel_joint_names, preserve_order=True),
                    "wheel_radius": 0.0765, "translation_threshold": 0.05, "yaw_threshold": 0.05,
                    "slip_std": 0.3, "stone_slip_std": 0.45},
        )
        self.rewards.rolling_progress.weight = 120.0
        # 平地组沿用 DogW1 相位接触奖励，并增加摆动抬腿高度跟踪。
        flat_configure_dog_w1_phase_swing_reward(self)
        phase = self.observations.policy.phase.params
        contact_params = self.rewards.phase_swing_clearance.params
        self.rewards.feet_contact.func = FlatPhaseContact
        # 平地组相位接触：前进/后退保持轮滚，横移和转向按相位抬腿；用 flat 标志屏蔽桩组。
        self.rewards.feet_contact.weight = 15.0
        self.rewards.feet_contact.params = {
            "sensor_cfg": plan_contacts,
            "command_name": phase["command_name"],
            "cycle_time": phase["cycle_time"],
            "stop_cycle_time": phase["stop_cycle_time"],
            "stop_duration": phase["stop_duration"],
            "translation_threshold": phase["translation_threshold"],
            "yaw_threshold": phase["yaw_threshold"],
            "stance_ratio": contact_params["stance_ratio"],
            "phase_offset": contact_params["phase_offset"],
            "contact_smoothing": contact_params["contact_smoothing"],
            "centered": True,
            "lateral_gait_threshold": 0.05,
        }
        self.rewards.phase_swing_clearance.func = FlatSwingClearance
        # 平地组摆动抬腿高度误差惩罚，与相位接触奖励配合形成抬腿步态。
        self.rewards.phase_swing_clearance.weight = -25.0
        self.rewards.phase_swing_clearance.params["lateral_gait_threshold"] = 0.05
        self.rewards.feet_contact_without_cmd.func = flat_standing_contact
        # 平地组无速度指令时保持四轮接地，不在原地反复抬腿。
        self.rewards.feet_contact_without_cmd.weight = 10.0
        self.rewards.feet_contact_without_cmd.params = {
            "command_name": phase["command_name"],
            "translation_threshold": phase["translation_threshold"],
            "yaw_threshold": phase["yaw_threshold"],
            "sensor_cfg": plan_contacts,
        }
        # 腾空时间奖励已关闭，抬腿由相位接触与摆动高度误差共同约束。
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.rolling_progress.func = flat_rolling_progress
        self.rewards.rolling_progress.params["stone_ratio"] = 0.5
        self.rewards.rolling_progress.weight = 120.0
        self.terminations.terrain_out_of_bounds = None
        # 成功属于任务终止状态，不能按 time limit truncation 进行价值 bootstrap。
        self.terminations.stones_goal = DoneTerm(func=stones_goal_reached, time_out=False)
        self.terminations.floor_contact = DoneTerm(
            func=floor_contact,
            params={"sensor_names": floor_sensor_names, "threshold": 1.0, "grace_s": 0.12},
        )
        self.terminations.missed_stone = None
        self.terminations.flat_boundary = None
        # 髋部擦碰由 undesired_contacts 惩罚；直立 base 碰撞有短恢复窗口，倒伏或持续压底才终止。
        self.terminations.illegal_contact = DoneTerm(
            func=base_contact_recovery,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base"]),
                    "threshold": 1.0, "grace_s": 0.50, "upright_threshold": 0.50},
        )
        self.rewards.base_contact = RewTerm(
            func=base_contact_penalty,
            weight=-1200.0 / (self.decimation * self.sim.dt),
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base"]),
                    "threshold": 1.0, "grace_s": 0.50},
        )
        self.curriculum.terrain_levels = None
        self.disable_zero_weight_rewards()
        # 统一压低回报目标尺度，优势归一化保持 PPO actor 更新方向，降低 critic 回归目标和 MSE 尺度。
        for reward_cfg in vars(self.rewards).values():
            if isinstance(reward_cfg, RewTerm):
                reward_cfg.weight *= 0.25
