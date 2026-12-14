# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Reward, observation, and curriculum helpers for dog_w1 mixed-terrain training."""

from __future__ import annotations

from collections.abc import Sequence
import torch

from .phase_observations import moving_command
from .rewards import FOOT_ORDER, stepping_command

# Sensor order matches leg/wheel order: FR, FL, RR, RL.
WHEEL_GROUND_SENSOR_ORDER = ("ground_FR", "ground_FL", "ground_RR", "ground_RL")


def wheel_obstacle_relief(
    env,
    wheel_ground_sensors: tuple[str, ...] = WHEEL_GROUND_SENSOR_ORDER,
    relief_threshold: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure per-wheel local terrain relief using the 4 wheel-mounted RayCasters.

    Returns:
        relief: (N, 4) local height range (max - min) under each wheel.
        obstacle_mask: (N, 4) bool mask where relief > relief_threshold.
        local_floor_z: (N, 4) minimum hit z under each wheel.
        local_peak_z: (N, 4) maximum hit z under each wheel.
    """
    floors = []
    peaks = []
    for name in wheel_ground_sensors:
        hits_z = env.scene.sensors[name].data.ray_hits_w[..., 2]
        finite = torch.isfinite(hits_z)
        safe_z = torch.where(finite, hits_z, env.scene.env_origins[:, 2:3])
        floors.append(safe_z.min(dim=1).values)
        peaks.append(safe_z.max(dim=1).values)
    local_floor_z = torch.stack(floors, dim=1)
    local_peak_z = torch.stack(peaks, dim=1)
    relief = (local_peak_z - local_floor_z).clamp_min(0.0)
    obstacle_mask = relief > relief_threshold
    return relief, obstacle_mask, local_floor_z, local_peak_z


def mixed_standing_posture(
    env,
    asset_cfg,
    command_name: str,
    wheel_ground_sensors: tuple[str, ...] = WHEEL_GROUND_SENSOR_ORDER,
    relief_threshold: float = 0.03,
    translation_threshold: float = 0.05,
    lateral_gait_threshold: float = 0.05,
    yaw_threshold: float = 0.05,
    joint_vel_weight: float = 0.04,
) -> torch.Tensor:
    """Hold nominal posture and quiet legs on flat ground during straight rolling/idle,
    while selectively releasing only the legs encountering obstacles or during stepping gaits.
    """
    data = env.scene[asset_cfg.name].data
    command = env.command_manager.get_command(command_name)
    stepping = stepping_command(command, lateral_gait_threshold, yaw_threshold)
    _, obstacle_mask, _, _ = wheel_obstacle_relief(env, wheel_ground_sensors, relief_threshold)

    # 遇障腿释放强约束(保留0.05弱正则)；未遇障腿保持1.0强稳态支撑；横移/转向时全释放走步态
    leg_scale = torch.where(obstacle_mask, 0.05, 1.0)
    leg_scale = torch.where(stepping[:, None], torch.zeros_like(leg_scale), leg_scale)

    error = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    vel = data.joint_vel[:, asset_cfg.joint_ids]
    if error.shape[1] != 3 * len(wheel_ground_sensors):
        raise ValueError("mixed_standing_posture expects 3 leg joints per wheel sensor (FR, FL, RR, RL).")

    pos_err = (error.reshape(env.num_envs, 4, 3).square() * leg_scale[:, :, None]).mean(dim=(1, 2))
    vel_err = (vel.reshape(env.num_envs, 4, 3).square().clamp(max=25.0) * leg_scale[:, :, None]).mean(dim=(1, 2))

    # 停机时加重约束，直行时保持适中约束
    idle = ~moving_command(command, translation_threshold, yaw_threshold)
    mode_gain = torch.where(idle, 1.5, 1.0)
    return (pos_err + joint_vel_weight * vel_err) * mode_gain


def mixed_flat_wheel_support(
    env,
    sensor_cfg,
    wheel_ground_sensors: tuple[str, ...] = WHEEL_GROUND_SENSOR_ORDER,
    command_name: str = "base_velocity",
    relief_threshold: float = 0.03,
    lateral_gait_threshold: float = 0.05,
    translation_threshold: float = 0.05,
    yaw_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize airborne wheels on flat ground during straight rolling."""
    command = env.command_manager.get_command(command_name)
    moving = moving_command(command, translation_threshold, yaw_threshold)
    stepping = stepping_command(command, lateral_gait_threshold, yaw_threshold)
    straight_moving = moving & ~stepping

    _, obstacle_mask, _, _ = wheel_obstacle_relief(env, wheel_ground_sensors, relief_threshold)
    flat_legs = ~obstacle_mask
    airborne = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] <= 0.0
    return (flat_legs & airborne).float().mean(dim=1) * straight_moving


def mixed_targeted_leg_lift(
    env,
    asset_cfg,
    wheel_ground_sensors: tuple[str, ...] = WHEEL_GROUND_SENSOR_ORDER,
    command_name: str = "base_velocity",
    wheel_radius: float = 0.0765,
    relief_threshold: float = 0.03,
    max_target_lift: float = 0.24,
    translation_threshold: float = 0.05,
    yaw_threshold: float = 0.05,
) -> torch.Tensor:
    """Reward lifting ONLY the specific wheel(s) encountering an obstacle up to the local obstacle height."""
    command = env.command_manager.get_command(command_name)
    moving = moving_command(command, translation_threshold, yaw_threshold)
    relief, obstacle_mask, local_floor_z, _ = wheel_obstacle_relief(env, wheel_ground_sensors, relief_threshold)

    asset = env.scene[asset_cfg.name]
    wheel_bottom_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - wheel_radius
    target_z = local_floor_z + relief.clamp(max=max_target_lift) + 0.02
    lift_score = torch.exp(-((wheel_bottom_z - target_z) / 0.06).square())

    # 只对真正遇障的那只/那侧轮子计分，未遇障的腿不得分也不鼓励抬起
    active_count = obstacle_mask.float().sum(dim=1).clamp_min(1.0)
    reward = (lift_score * obstacle_mask.float()).sum(dim=1) / active_count
    has_obstacle = obstacle_mask.any(dim=1)
    upright = (-asset.data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return reward * has_obstacle * moving * upright


def mixed_obstacle_wheel_rolling(
    env,
    asset_cfg,
    joint_cfg,
    wheel_ground_sensors: tuple[str, ...] = WHEEL_GROUND_SENSOR_ORDER,
    command_name: str = "base_velocity",
    wheel_radius: float = 0.0765,
    relief_threshold: float = 0.03,
    translation_threshold: float = 0.05,
    yaw_threshold: float = 0.05,
) -> torch.Tensor:
    """Reward keeping wheels spinning in the commanded direction during obstacle traversal."""
    command = env.command_manager.get_command(command_name)
    vx_cmd = command[:, 0]
    forward_moving = vx_cmd.abs() >= translation_threshold
    _, obstacle_mask, _, _ = wheel_obstacle_relief(env, wheel_ground_sensors, relief_threshold)
    has_obstacle = obstacle_mask.any(dim=1)

    data = env.scene[asset_cfg.name].data
    wheel_vel = data.joint_vel[:, joint_cfg.joint_ids]
    # 轮速线速度与前进指令方向一致时给予正向奖励，鼓励轮子辅助爬坡/翻墙/越轮胎
    cmd_sign = torch.sign(vx_cmd)[:, None]
    target_wheel_speed = (vx_cmd.abs() / wheel_radius).clamp_min(2.0)[:, None]
    rolling_ratio = (wheel_vel * cmd_sign / target_wheel_speed).clamp(0.0, 1.2)
    upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return rolling_ratio.mean(dim=1) * has_obstacle * forward_moving * upright


def mixed_wheel_contact_forces(env, sensor_cfg) -> torch.Tensor:
    """Privileged critic observation: contact force norm on the 4 wheels."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    return torch.linalg.vector_norm(forces, dim=-1)


def terrain_levels_mixed(env, env_ids: Sequence[int]) -> torch.Tensor:
    """Curriculum for mixed terrains based on commanded distance traveled."""
    terrain = env.scene.terrain
    asset = env.scene["robot"]
    command = env.command_manager.get_command("base_velocity")

    distance = torch.linalg.vector_norm(
        asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
    )
    cmd_speed = torch.linalg.vector_norm(command[env_ids, :2], dim=1)
    expected_distance = (cmd_speed * env.max_episode_length_s).clamp_min(1.5)

    failed = env.termination_manager.terminated[env_ids]
    move_up = ~failed & (distance > expected_distance * 0.65)
    move_down = failed | (distance < expected_distance * 0.35)
    # 静止命令环境不降级
    stationary = cmd_speed < 0.05
    move_up = move_up & ~stationary
    move_down = move_down & ~stationary

    terrain.update_env_origins(env_ids, move_up, move_down)
    return terrain.terrain_levels.float().mean()
