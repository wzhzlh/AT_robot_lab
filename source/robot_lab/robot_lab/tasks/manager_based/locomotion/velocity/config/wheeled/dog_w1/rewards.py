"""DogW1 轮端支撑、迈步与地形净空奖励。"""

import math

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import RayCaster

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rewards import slow_roll_on_level_ground
from robot_lab.terrain_raycast import raycast_mesh
from .phase_observations import DogW1Phase, moving_command


FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def phase_gait_targets(phase, stance_ratio, swing_height, phase_offset=0.5, contact_smoothing=0.0):
    """FL/RR are synchronous; FR/RL lag half a cycle. Heights are above support."""
    if not 0.5 <= stance_ratio < 1.0:
        raise ValueError("dog_w1 stance_ratio must be in [0.5, 1.0).")
    if not 0.0 <= phase_offset < 1.0:
        raise ValueError("dog_w1 phase_offset must be in [0, 1).")
    if contact_smoothing < 0:
        raise ValueError("dog_w1 contact_smoothing must be nonnegative.")
    opposite = (phase + phase_offset) % 1.0
    leg_phase = torch.stack((phase, opposite, opposite, phase), dim=1)
    stance = leg_phase < stance_ratio
    if contact_smoothing > 0:
        # Same smooth contact window as dog2's PhaseSwingClearance.
        score = torch.cos(2 * math.pi * (leg_phase - 0.5 * stance_ratio))
        stance = torch.sigmoid((score - math.cos(math.pi * stance_ratio)) / contact_smoothing)
    swing = ((leg_phase - stance_ratio) / (1.0 - stance_ratio)).clamp(0.0, 1.0)
    clearance = swing_height * torch.sin(math.pi * swing)
    return stance, clearance


def stepping_command(command, lateral_threshold, yaw_threshold):
    """Request a leg gait for lateral translation or yaw."""
    return (command[:, 1].abs() >= lateral_threshold) | (command[:, 2].abs() >= yaw_threshold)


def wheel_support(env, sensor_cfg):
    """固定六桩和平地混训按轮端运动学评分，其他任务沿用各自的传感器。"""
    if sensor_cfg is None:
        return env.command_manager.get_term("base_velocity").loaded()
    return env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.0


def standing_contact(env, command_name, sensor_cfg, translation_threshold=0.05, yaw_threshold=0.05):
    """Reward ongoing wheel support, not only the first frame of touchdown."""
    contacts = wheel_support(env, sensor_cfg)
    command = env.command_manager.get_command(command_name)
    stationary = ~moving_command(command, translation_threshold, yaw_threshold)
    upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return contacts.float().sum(dim=1) * stationary * upright


def wheel_step_contact(env, command_name, sensor_cfg, asset_cfg, wall_contact_gait=False, flat_steps=False):
    """直行保持支撑，横移和转向鼓励短暂离地后落轮，不指定腿序。"""
    command = env.command_manager.get_command(command_name)
    stepping = stepping_command(command, .05, .05)
    contact = wheel_support(env, sensor_cfg)
    support = contact.float()
    if wall_contact_gait:
        state = env.reward_manager.get_term_cfg("wall_response_hip").func
        state.evaluate(env)
        stepping = stepping & ~env.command_manager.get_term(command_name).wall_episode
        # 被墙阻挡的轮子可离地或贴墙滚动，其余轮子继续支撑。
        support = torch.where(state.values["swing_eligible"], 1., support)
    data = env.scene.sensors[sensor_cfg.name].data
    air = data.current_air_time[:, sensor_cfg.body_ids]
    # 允许一至两轮同时迈步，长时间悬空不给分。
    swing = (air / .08).clamp(0., 1.) * ((.32 - air) / .12).clamp(0., 1.)
    step = swing.sum(dim=1) * .5 * (contact.sum(dim=1) >= 2)
    wheels = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    if flat_steps:
        # 只有轮底实际离地且还有支撑才给摆腿分，落地再奖励，长时间悬空扣分。
        robot = env.scene[asset_cfg.name].data
        clearance = robot.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3] - .0765
        lift = (clearance / .035).clamp(0., 1.) * (~contact)
        landed = data.last_air_time[:, sensor_cfg.body_ids]
        touchdown = contact & (data.current_contact_time[:, sensor_cfg.body_ids] <= env.step_dt)
        stride = touchdown * ((landed - .045) / .08).clamp(0., 1.) * (landed < .32)
        supported = contact.sum(dim=1) >= 2
        # 迈步时跟踪完整平面指令，不能靠前后窜动或转弯时的平移换取抬腿分。
        xy_error = robot.root_lin_vel_b[:, :2] - command[:, :2]
        error = xy_error.square().sum(1) / .09
        error += (robot.root_ang_vel_b[:, 2] - command[:, 2]).square() / .36
        score = (.3 + .7 * torch.exp(-error)) * supported
        step = ((lift * swing).sum(1) + 2. * stride.sum(1)) * score
        # 低速下四轮不动也能获得较高速度分，因此额外要求产生有效迈步。
        slow = command.abs().amax(1) < .2
        step += slow * (.5 * step - .4 * contact.all(1))
        step -= (air > .32).float().sum(1) + (~supported).float()
        # 纯横移和原地转向抑制轮驱，混合指令保留同向滚动。
        rolling = wheels * wheels.new_tensor([-1., 1., -1., 1.])
        spread = (rolling - rolling.mean(1, keepdim=True)).square().mean(1)
        pure = command[:, 0].abs() < .05
        cost = torch.where(pure, wheels.square().mean(1), spread)
        step -= .025 * cost.clamp(max=50.)
        # FR、FL、RR、RL 已换算为同一前进方向。约束实际左右差速和主动轮驱，
        # 不锁轮，保留落地缓冲。原地转向另约束机身水平速度。
        differential = (rolling[:, ::2] - rolling[:, 1::2]).mean(1)
        drive = env.action_manager.action[:, -4:].square().mean(1)
        step -= pure * (.045 * differential.square() + .6 * drive).clamp(max=1.5)
        turn = pure & (command[:, 1].abs() < .05)
        # 过滤单步内的重心摆动。横移只约束持续前后窜动，转向约束两个方向的漂移。
        mean_error = env.command_manager.get_term(command_name).filtered_error
        mean_error[:, :2].lerp_(xy_error, env.step_dt / .35)
        mean_error[:, 2].lerp_(robot.root_ang_vel_b[:, 2] - command[:, 2], env.step_dt / .35)
        drift = pure * mean_error[:, 0].square() + turn * mean_error[:, 1].square()
        step -= (.65 + .55 * turn) * (1. - torch.exp(-drift / .0025))
        step -= (pure & ~turn) * .35 * (1. - torch.exp(-mean_error[:, 1].square() / .0144))
        step -= pure * .35 * (1. - torch.exp(-mean_error[:, 2].square() / .01))
        step -= turn * (5. * robot.root_lin_vel_b[:, :2].square().sum(1)).clamp(max=1.)
        # 直行时兼顾轮地支撑和目标前进速度，避免为了少滑动而系统性减速。
        lifted = ((clearance > .015) & ~contact).float().sum(1)
        support = support - .6 * (slow * lifted)[:, None]
        width = torch.where(slow, .0064, .0225)
        support -= .5 * (1. - torch.exp(-xy_error[:, :1].square() / width[:, None]))
    else:
        step -= .015 * wheels.square().mean(dim=1).clamp(max=50.)
    upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0., .7) / .7
    return torch.where(stepping, step, support.mean(dim=1)) * moving_command(command, .05, .05) * upright


class PhaseContactReward(ManagerTermBase):
    """Reward each wheel matching its phase-dependent stance/swing state."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.params["sensor_cfg"] is not None and list(cfg.params["sensor_cfg"].body_names) != FOOT_ORDER:
            raise ValueError("PhaseContactReward requires ordered FL, FR, RL, RR wheel contacts.")
        self.clock = DogW1Phase(cfg, env)
        self.debug_metrics = {}

    def reset(self, env_ids=None):
        self.clock.reset(env_ids)

    def __call__(self, env, sensor_cfg, command_name, cycle_time, stop_cycle_time, stop_duration,
                 translation_threshold, yaw_threshold, stance_ratio, phase_offset=0.5, contact_smoothing=0.07, centered=False,
                 lateral_gait_threshold=None, reward_rolling_support=True, flat_roll=None):
        phase_features = self.clock(env, command_name, cycle_time, stop_cycle_time, stop_duration,
                                    translation_threshold, yaw_threshold)
        phase = self.clock.phase
        stance, _ = phase_gait_targets(phase, stance_ratio, 0.0, phase_offset, contact_smoothing)
        command = env.command_manager.get_command(command_name)
        if lateral_gait_threshold is not None:
            stepping = stepping_command(command, lateral_gait_threshold, yaw_threshold)
            stance = torch.where(stepping[:, None], stance, torch.ones_like(stance))
        contact = wheel_support(env, sensor_cfg)
        match = 1.0 - (contact.float() - stance.float()).square().mean(dim=1)
        if centered:
            # Per wheel: +1 for correct support/swing, -1 for wrong state.
            # Four permanently grounded wheels no longer receive ~half the maximum.
            match = ((2.0 * contact.float() - 1.0) * (2.0 * stance.float() - 1.0)).mean(dim=1)
        moving = moving_command(command, translation_threshold, yaw_threshold)
        if lateral_gait_threshold is not None and not reward_rolling_support:
            moving = moving & stepping
            if flat_roll is not None:
                moving |= slow_roll_on_level_ground(env, command, **flat_roll)
        upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
        self.debug_metrics = {"desired_contact": stance.detach(), "actual_contact": contact.detach(),
                              "phase": phase_features.detach()}
        return match * moving * upright


class PhaseSwingClearance(ManagerTermBase):
    """Track a sine lift in swing, using terrain height under each wheel center."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if list(cfg.params["asset_cfg"].body_names) != FOOT_ORDER:
            raise ValueError("PhaseSwingClearance requires ordered FL, FR, RL, RR wheel bodies.")
        self.clock = DogW1Phase(cfg, env)
        terrain_cfg = cfg.params.get("terrain_sensor_cfg")
        self.scanner = env.scene.sensors[terrain_cfg.name] if terrain_cfg is not None else None
        self.mesh = None
        self.debug_metrics = {}

    def reset(self, env_ids=None):
        self.clock.reset(env_ids)

    def __call__(self, env, asset_cfg, command_name, cycle_time, stop_cycle_time, stop_duration,
                 translation_threshold, yaw_threshold, stance_ratio, swing_height, foot_radius,
                 phase_offset=0.5, contact_smoothing=0.07, turn_height_bonus=0.0, terrain_sensor_cfg=None,
                 max_ground_clearance=None, lateral_gait_threshold=None):
        self.clock(env, command_name, cycle_time, stop_cycle_time, stop_duration,
                   translation_threshold, yaw_threshold)
        command = env.command_manager.get_command(command_name)
        turning = ((command[:, 2].abs() > 0.2)
                   & (torch.linalg.vector_norm(command[:, :2], dim=1) < translation_threshold))
        lift_height = swing_height + turn_height_bonus * turning[:, None]
        stance, target = phase_gait_targets(
            self.clock.phase, stance_ratio, lift_height, phase_offset, contact_smoothing,
        )
        asset = env.scene[asset_cfg.name]
        positions = asset.data.body_pos_w[:, asset_cfg.body_ids]
        terrain_height = env.scene.env_origins[:, 2:3].expand_as(target)
        valid = torch.ones_like(target, dtype=torch.bool)
        if terrain_sensor_cfg is not None:
            if self.mesh is None:
                self.mesh = RayCaster.meshes[self.scanner.cfg.mesh_prim_paths[0]]
            starts = positions.clone()
            starts[..., 2] = torch.maximum(positions[..., 2], asset.data.root_pos_w[:, None, 2]) + 0.5
            directions = torch.zeros_like(starts)
            directions[..., 2] = -1.0
            hits, _, normals, _ = raycast_mesh(starts, directions, mesh=self.mesh,
                                               max_dist=3.0, return_normal=True)
            valid = torch.isfinite(hits).all(dim=-1) & torch.isfinite(normals).all(dim=-1) & (normals[..., 2].abs() > 0.5)
            terrain_height = torch.where(valid, hits[..., 2], terrain_height)
        if max_ground_clearance is not None:
            # Tires: do not ask for another full swing height above the tire top.
            ceiling = env.scene.env_origins[:, 2:3] + max_ground_clearance
            target = torch.minimum(terrain_height + target, ceiling) - terrain_height
        clearance = positions[..., 2] - terrain_height - foot_radius
        swing = (1.0 - stance.float()) * valid
        error = ((clearance - target).square() * swing).sum(dim=1) / swing.sum(dim=1).clamp_min(1)
        moving = moving_command(command, translation_threshold, yaw_threshold)
        self.debug_metrics = {"phase": self.clock.phase.detach(), "desired_contact": stance.detach(),
                              "target_clearance": target.detach(), "clearance": clearance.detach(),
                              "terrain_valid": valid.detach()}
        if lateral_gait_threshold is not None:
            moving = stepping_command(command, lateral_gait_threshold, yaw_threshold)
        return error * moving


def lateral_velocity_error(env, command_name, asset_cfg):
    """Dense lateral error without the XY exponential's vanishing gradient at large errors."""
    command = env.command_manager.get_command(command_name)
    velocity = env.scene[asset_cfg.name].data.root_lin_vel_b
    return (command[:, 1] - velocity[:, 1]).square()


def wheel_contact_velocity(link_position, com_position, com_velocity, angular_velocity, radius):
    """Velocity of the bottom tread point on a horizontal fixed ground plane.

    PhysX body_lin_vel_w is COM velocity; body_pos_w is link origin (wheel center).
    Use absolute world velocity including full wheel spin, with no hardcoded
    left/right wheel signs and no subtraction of chassis velocity.
    """
    offset = link_position - com_position
    offset = offset.clone()
    offset[..., 2] -= radius
    return com_velocity + torch.cross(angular_velocity, offset, dim=-1)


def wheel_ground_slip(env, sensor_cfg, asset_cfg, wheel_radius, step_scale=1.):
    """Flat-ground tangential tread slip, gated by ongoing wheel contact."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    velocity = wheel_contact_velocity(
        data.body_pos_w[:, ids], data.body_com_pos_w[:, ids],
        data.body_lin_vel_w[:, ids], data.body_ang_vel_w[:, ids], wheel_radius,
    )
    contact = wheel_support(env, sensor_cfg)
    slip = (torch.linalg.vector_norm(velocity[..., :2], dim=-1) * contact).sum(dim=1)
    if step_scale != 1.:
        stepping = stepping_command(env.command_manager.get_command("base_velocity"), .05, .05)
        slip *= torch.where(stepping, step_scale, 1.)
    return slip


def stationary_wheel_velocity(env, asset_cfg, command_name, translation_threshold=0.05, yaw_threshold=0.05,
                              action_cost=0.):
    command = env.command_manager.get_command(command_name)
    stationary = ~moving_command(command, translation_threshold, yaw_threshold)
    cost = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids].square().mean(dim=1)
    if action_cost:
        # 停车时执行器已置零，但上一帧的原始轮速动作仍会反馈给 HIM。
        cost += action_cost * env.action_manager.action[:, -4:].square().mean(1)
    return cost * stationary


def base_height_above_support_l2(
    env, target_height, asset_cfg, wheel_cfg, wheel_radius=0.0765, contact_sensor_cfg=None,
    sensor_cfg=None,  # legacy RewTerm param from base_height_l2; intentionally unused
):
    """Track base height relative to the supporting wheels, not world Z.

    The tire field uses raised annuli with open centers;
    height_scanner_base only shoots 3x3 rays over a 0.1 m patch, so it can easily
    miss the tire and report ground height while the wheels stand on the tire.
    Using the lowest contacting wheel bottom as the support plane keeps the
    target height climbing with the robot.
    """
    asset = env.scene[asset_cfg.name]
    wheel_bottom = asset.data.body_pos_w[:, wheel_cfg.body_ids, 2] - wheel_radius
    if contact_sensor_cfg is not None:
        sensor = env.scene.sensors[contact_sensor_cfg.name]
        contact = sensor.data.current_contact_time[:, contact_sensor_cfg.body_ids] > 0.0
        wheel_bottom = torch.where(contact, wheel_bottom, torch.full_like(wheel_bottom, float("inf")))
        grounded = contact.any(dim=1)
        support_z = torch.where(grounded, wheel_bottom.min(dim=1).values, env.scene.env_origins[:, 2])
    else:
        support_z = wheel_bottom.min(dim=1).values

    desired = support_z + target_height
    reward = torch.square(asset.data.root_pos_w[:, 2] - desired)
    reward *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return reward



def standing_joint_velocity(env, command_name, asset_cfg, lateral_gait_threshold=None, yaw_threshold=0.05):
    """Dog2-style standing motion penalty, with wheel joints selected separately."""
    command = env.command_manager.get_command(command_name)
    steady_legs = ~moving_command(command) if lateral_gait_threshold is None else ~stepping_command(
        command, lateral_gait_threshold, yaw_threshold,
    )
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return velocity.square().mean(dim=1).clamp(max=25.0) * steady_legs


def standing_posture(env, command_name, asset_cfg, lateral_gait_threshold=None, yaw_threshold=0.05):
    """Quadratic nominal leg posture, rather than a strong global L1 constraint."""
    data = env.scene[asset_cfg.name].data
    error = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    command = env.command_manager.get_command(command_name)
    steady_legs = ~moving_command(command) if lateral_gait_threshold is None else ~stepping_command(
        command, lateral_gait_threshold, yaw_threshold,
    )
    return error.square().mean(dim=1) * steady_legs


def zero_command_standing_joint(env, command_name, asset_cfg, translation_threshold=0.05, yaw_threshold=0.05):
    """Zero-command only: pull the joints back to the standing joint state.

    ``standing_posture`` also holds the pose while rolling straight; this term is
    gated on a strict zero command so a stopped robot recovers its nominal stand
    instead of freezing in whatever pose a disturbance left it in.
    """
    data = env.scene[asset_cfg.name].data
    error = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    idle = ~moving_command(env.command_manager.get_command(command_name), translation_threshold, yaw_threshold)
    return error.square().mean(dim=1) * idle


def standing_base_velocity(env, command_name, asset_cfg):
    data = env.scene[asset_cfg.name].data
    speed = data.root_lin_vel_b.square().sum(dim=1) + data.root_ang_vel_b.square().sum(dim=1)
    return speed * ~moving_command(env.command_manager.get_command(command_name))
