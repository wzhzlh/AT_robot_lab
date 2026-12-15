# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Reward, observation, and curriculum helpers for dog_w1 mixed-terrain training."""

from __future__ import annotations

from collections.abc import Sequence
import torch

from .commands import DogW1VelocityCommand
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
        obstacle_mask: (N, 4) 相邻采样点高差超过阈值的轮子。
        local_floor_z: (N, 4) minimum hit z under each wheel.
        local_peak_z: (N, 4) maximum hit z under each wheel.
    """
    # 同一步的四个奖励共用一次计算。相邻射线的高度突变可区分连续坡面和台阶。
    key = (env.common_step_counter, wheel_ground_sensors, relief_threshold)
    cached = getattr(env, "_mixed_relief", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    z = torch.stack([env.scene.sensors[n].data.ray_hits_w[..., 2] for n in wheel_ground_sensors], dim=1)
    z = torch.where(torch.isfinite(z), z, env.scene.env_origins[:, None, 2:3])
    local_floor_z, local_peak_z = torch.aminmax(z, dim=2)
    relief = local_peak_z - local_floor_z
    grid = z.reshape(env.num_envs, 4, 9, 4)
    jump = torch.maximum(grid.diff(dim=2).abs().amax((2, 3)), grid.diff(dim=3).abs().amax((2, 3)))
    obstacle_mask = jump > relief_threshold
    env._mixed_relief = (key, (relief, obstacle_mask, local_floor_z, local_peak_z))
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
    sensor_cfg,
    wheel_ground_sensors: tuple[str, ...] = WHEEL_GROUND_SENSOR_ORDER,
    command_name: str = "base_velocity",
    wheel_radius: float = 0.0765,
    relief_threshold: float = 0.03,
    max_target_lift: float = 0.24,
    rise_gain: float = 0.16,
    translation_threshold: float = 0.05,
    yaw_threshold: float = 0.05,
) -> torch.Tensor:
    """Reward lifting ONLY the specific wheel(s) encountering an obstacle up to the local obstacle height."""
    command = env.command_manager.get_command(command_name)
    moving = moving_command(command, translation_threshold, yaw_threshold)
    relief, obstacle_mask, local_floor_z, _ = wheel_obstacle_relief(env, wheel_ground_sensors, relief_threshold)

    asset = env.scene[asset_cfg.name]
    wheel_bottom_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - wheel_radius
    target = relief.clamp(max=max_target_lift) + 0.025
    height = wheel_bottom_z - local_floor_z
    # 接地轮停在台阶顶面时不算摆腿。未达到目标时也提供连续反馈。
    airborne = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] <= 0.
    reached = (height / target).clamp(0., 1.)
    clearance = torch.exp(-((height - target) / .055).square())
    lift_score = reached * (.35 + .65 * clearance)
    # 被障碍挡住时，仅在轮子实际向上运动且尚未到达目标时给少量起抬分。
    vz = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
    rising = (vz / .45).clamp(0., 1.) * (1. - reached)
    active = obstacle_mask & airborne
    count = obstacle_mask.float().sum(1).clamp_min(1.)
    upright = (-asset.data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    progress = (asset.data.root_lin_vel_b[:, 0] * command[:, 0].sign() / command[:, 0].abs().clamp_min(.2)).clamp(0., 1.)
    straight = moving & ~stepping_command(command, .05, yaw_threshold)
    # 轮子顶住障碍时，侧面接触尚未消失。允许有支撑的起抬先得少量反馈。
    supported = (~airborne).sum(1) >= 2
    swing = lift_score * active * progress[:, None]
    onset = rising * obstacle_mask * (height > -.01)
    score = swing + rise_gain * onset
    return score.sum(1) / count * straight * upright * supported


def mixed_obstacle_wheel_rolling(
    env,
    asset_cfg,
    joint_cfg,
    sensor_cfg,
    on_obstacle: bool = True,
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
    speed = wheel_vel * wheel_radius * wheel_vel.new_tensor([-1., 1., -1., 1.])
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.
    progress = (data.root_lin_vel_b[:, 0] * vx_cmd.sign() / vx_cmd.abs().clamp_min(.2)).clamp(0., 1.)
    match = torch.exp(-((speed - vx_cmd[:, None]) / .30).square())
    # 轮子静止、反转或空转都不能靠机身惯性取得满分。
    drive = (speed * vx_cmd.sign()[:, None] / vx_cmd.abs().clamp_min(.2)[:, None]).clamp(0., 1.)
    straight = forward_moving & ~stepping_command(command, .05, yaw_threshold)
    # 遇障轮离地时不要求它继续驱动。未遇障轮缺失接触仍扣分，至少两轮支撑。
    contribution = match * contact * drive
    if on_obstacle:
        expected = (contact | ~obstacle_mask).sum(1).clamp_min(2)
        roll = contribution.sum(1) / expected * (contact.sum(1) >= 2) * progress
    else:
        roll = contribution.mean(1) * progress
    return roll * straight * (has_obstacle == on_obstacle)


def mixed_step_wheel_cost(env, joint_cfg, command_name="base_velocity", wheel_radius=.0765):
    """横移与转向抑制差速。复合指令允许四轮共同提供纵向速度。"""
    command = env.command_manager.get_command(command_name)
    vel = env.scene[joint_cfg.name].data.joint_vel[:, joint_cfg.joint_ids]
    speed = vel * wheel_radius * vel.new_tensor([-1., 1., -1., 1.])
    error = speed - command[:, :1]
    cost = error.square().mean(1) + .5 * speed.var(1, unbiased=False)
    return cost.clamp_max(1.) * stepping_command(command, .05, .05)


def mixed_crossing_progress(env, sensor_cfg, command_name="base_velocity"):
    """仅在障碍附近奖励沿初始指令方向新走过的距离，往复移动不重复得分。"""
    term = env.command_manager.get_term(command_name)
    cmd = env.command_manager.get_command(command_name)
    delta = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    yaw = term.start_heading
    distance = (delta[:, 0] * yaw.cos() + delta[:, 1] * yaw.sin()) * cmd[:, 0].sign()
    gain = (distance - term.best_distance).clamp_min(0.)
    term.best_distance.copy_(torch.maximum(distance, term.best_distance))
    straight = (cmd[:, 0].abs() > .05) & ~stepping_command(cmd, .05, .05)
    obstacle = wheel_obstacle_relief(env)[1].any(1)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.
    supported = contact.sum(1) >= 2
    return (gain / (env.step_dt * cmd[:, 0].abs().clamp_min(.2))).clamp_max(1.) * straight * obstacle * supported


class MixedVelocityCommand(DogW1VelocityCommand):
    """静止 10%，其余按直行、横移、转向、复合运动分配。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.start_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.best_distance = torch.zeros(self.num_envs, device=self.device)
        self.start_heading = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.best_distance[ids] = 0.
        self.start_step[ids] = self._env.common_step_counter
        self.start_heading[ids] = self.robot.data.heading_w[ids]
        mode, sign, unit = torch.rand(3, len(ids), device=self.device)
        direction = torch.where(sign < .5, -1., 1.)
        vx = (.35 + .55 * unit) * torch.where(sign < .2, -1., 1.)
        lateral = direction * (.20 + .40 * unit)
        turn = direction * (.35 + .65 * unit)
        self.vel_command_b[ids, 0] = torch.where(mode < .60, vx, torch.where(mode >= .90, .45, 0.))
        self.vel_command_b[ids, 1] = lateral * ((mode >= .60) & (mode < .75))
        self.vel_command_b[ids, 2] = turn * (mode >= .75)


def mixed_tile_exit(env):
    delta = env.scene["robot"].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return delta.abs().amax(1) >= 3.45


def terrain_levels_mixed(env, env_ids: Sequence[int]):
    terrain = env.scene.terrain
    cmd = env.command_manager.get_command("base_velocity")[env_ids]
    delta = env.scene["robot"].data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    distance = delta.abs().amax(1)
    # 只用直线穿越回合评估，转向、静止和随机截短的首回合不因位移小降级。
    straight = (cmd[:, 0].abs() > .05) & ~stepping_command(cmd, .05, .05)
    failed = env.termination_manager.terminated[env_ids]
    term = env.command_manager.get_term("base_velocity")
    yaw = term.start_heading[env_ids]
    progress = (delta[:, 0] * yaw.cos() + delta[:, 1] * yaw.sin()) * cmd[:, 0].sign()
    complete = (env.common_step_counter - term.start_step[env_ids]) >= env.max_episode_length - 1
    up = straight & ~failed & (distance >= 3.45) & (progress >= 3.)
    down = straight & (failed | (complete & (progress < 2.9)))
    terrain.update_env_origins(env_ids, up, down)
    levels = terrain.terrain_levels.float()
    result = {"mean": levels.mean()}
    cfg = terrain.cfg.terrain_generator
    col = terrain.terrain_types.float() / cfg.num_cols + .001
    start = 0.
    for name, sub in cfg.sub_terrains.items():
        end = start + sub.proportion
        mask = (col >= start) & (col < end)
        result[name] = (levels * mask).sum() / mask.sum().clamp_min(1)
        if name != "flat":
            attempts = (straight & (failed | complete | (distance >= 3.45))) & mask[env_ids]
            result[name + "_passes"] = (up & attempts).float().sum()
            result[name + "_attempts"] = attempts.float().sum()
        start = end
    return result
