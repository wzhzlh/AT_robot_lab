"""DogW1 wheel contact, sliding and standing rewards."""

import torch

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rewards import feet_air_time
from .commands import moving_command


def stepping_command(command, lateral_threshold, yaw_threshold):
    """Request a leg gait for lateral translation or yaw."""
    return (command[:, 1].abs() >= lateral_threshold) | (command[:, 2].abs() >= yaw_threshold)


def standing_contact(env, command_name, sensor_cfg, translation_threshold=0.05, yaw_threshold=0.05):
    """Reward ongoing wheel support, not only the first frame of touchdown."""
    sensor = env.scene.sensors[sensor_cfg.name]
    contacts = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    command = env.command_manager.get_command(command_name)
    stationary = ~moving_command(command, translation_threshold, yaw_threshold)
    upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return contacts.float().sum(dim=1) * stationary * upright


def wheel_support(env, command_name, sensor_cfg, support_wheels,
                  translation_threshold=0.05, yaw_threshold=0.05, straight_only=False):
    """Reward measured wheel support during motion."""
    command = env.command_manager.get_command(command_name)
    enabled = moving_command(command, translation_threshold, yaw_threshold)
    if straight_only:
        enabled &= ~stepping_command(command, translation_threshold, yaw_threshold)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    support = contact.sum(dim=1).clamp(max=support_wheels) / support_wheels
    upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return support * upright * enabled


def stepping_air_time(env, command_name, threshold, sensor_cfg, lateral_gait_threshold, yaw_threshold):
    """Use ATDog's touchdown reward for lateral and turning commands on flat ground."""
    command = env.command_manager.get_command(command_name)
    stepping = stepping_command(command, lateral_gait_threshold, yaw_threshold)
    return feet_air_time(env, command_name, sensor_cfg, threshold) * stepping


def stepping_wheel_differential(env, command_name, asset_cfg, wheel_radius, lateral_gait_threshold, yaw_threshold):
    """Discourage differential wheel steering when lateral motion or yaw calls for steps."""
    robot = env.scene[asset_cfg.name]
    heading = robot.data.heading_w
    lateral_axis = torch.stack((-torch.sin(heading), torch.cos(heading)), dim=1)
    angular_velocity = robot.data.body_ang_vel_w[:, asset_cfg.body_ids, :2]
    rolling_speed = wheel_radius * (angular_velocity * lateral_axis[:, None, :]).sum(dim=2)
    command = env.command_manager.get_command(command_name)
    return rolling_speed.var(dim=1, unbiased=False) * stepping_command(command, lateral_gait_threshold, yaw_threshold)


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


def wheel_ground_slip(env, sensor_cfg, asset_cfg, wheel_radius):
    """Flat-ground tangential tread slip, gated by ongoing wheel contact."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    velocity = wheel_contact_velocity(
        data.body_pos_w[:, ids], data.body_com_pos_w[:, ids],
        data.body_lin_vel_w[:, ids], data.body_ang_vel_w[:, ids], wheel_radius,
    )
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    return (torch.linalg.vector_norm(velocity[..., :2], dim=-1) * contact).sum(dim=1)


def stationary_wheel_velocity(env, asset_cfg, command_name, translation_threshold=0.05, yaw_threshold=0.05):
    command = env.command_manager.get_command(command_name)
    stationary = ~moving_command(command, translation_threshold, yaw_threshold)
    return env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids].square().mean(dim=1) * stationary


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
