"""DogW1 command semantics: stopping means zero translation AND zero yaw."""

import torch

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rewards import level_rolling_ground
from .phase_observations import moving_command
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand


class DogW1VelocityCommand(UniformThresholdVelocityCommand):
    def _update_command(self):
        # 键盘回放时，策略、轮速动作和停车判断必须使用同一条指令。
        if getattr(self, "keyboard", None) is not None:
            self.vel_command_b[:] = torch.as_tensor(self.keyboard.advance(), device=self.device)
            return
        # Preserve heading and pure-yaw commands. The upstream is_standing_env
        # mask, rather than translation magnitude, defines sampled full stops.
        UniformVelocityCommand._update_command(self)



class DogW1FlatVelocityCommand(DogW1VelocityCommand):
    """Include dedicated forward/backward samples in flat training."""

    def _resample_command(self, env_ids):
        sample_axes = getattr(self.cfg, "sample_flat_axes", False)
        if sample_axes:
            previous = self.vel_command_b[env_ids].clone()
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        draw = torch.rand(len(env_ids), device=self.device)
        active = ~self.is_standing_env[env_ids]
        if sample_axes:
            # 仅供平地奖励估计持续漂移，每次换指令都清除上段的速度偏差。
            if not hasattr(self, "filtered_error"):
                self.filtered_error = torch.zeros_like(self.vel_command_b)
            self.filtered_error[env_ids] = 0.
            # 练习停车后慢速起步，尤其是容易误触发迈步的低速倒车。
            continuing = self._env.episode_length_buf[env_ids] > 0
            restart = continuing & ~moving_command(previous, .05, .05)
            # 非停车指令中直行 25%、横移 32%、转向 32%、混合运动 11%。
            ranges = self.cfg.ranges
            for axis, lower, upper, low_ratio, bounds in (
                (0, 0., .25, .45, ranges.lin_vel_x),
                (1, .25, .57, .30, ranges.lin_vel_y),
                (2, .57, .89, .40, ranges.ang_vel_z),
            ):
                group = active & (draw >= lower) & (draw < upper)
                ids = env_ids[group]
                self.is_heading_env[ids] = False
                self.vel_command_b[ids] = 0.
                # 低速直行也要练习四轮滚动，避免低速转向的迈步泛化到前后运动。
                unit = torch.rand(len(ids), device=self.device)
                unit = torch.where(restart[group], unit * low_ratio, unit)
                direction = torch.randint(0, 2, (len(ids),), device=self.device) * 2 - 1
                limit = torch.where(direction > 0, bounds[1], -bounds[0])
                speed = torch.where(unit < low_ratio, .07 + .13 * unit / low_ratio,
                                    .2 + (unit - low_ratio) * (limit - .2) / (1. - low_ratio))
                self.vel_command_b[ids, axis] = (speed * direction).clamp(*bounds)
                if axis < 2:
                    # 在原分组内练习高速反向，不把上回合的末指令带入重置。
                    reverse = group & (draw < lower + .15) & (previous[:, axis].abs() >= .65)
                    reverse &= continuing
                    self.vel_command_b[env_ids[reverse], axis] = (-previous[reverse, axis]).clamp(*bounds)
            return
        straight_ids = env_ids[(draw < .25) & active]
        self.is_heading_env[straight_ids] = False
        self.vel_command_b[straight_ids, 0] = torch.empty(len(straight_ids), device=self.device).uniform_(
            *self.cfg.ranges.lin_vel_x,
        )
        self.vel_command_b[straight_ids, 1:3] = 0.



class DogW1TiresVelocityCommand(DogW1VelocityCommand):
    """Supply slow straight commands after the inherited 0.2 m/s deadband."""

    slow_forward_ratio = 0.35  # Fraction of non-standing commands.
    slow_forward_range = (0.05, 0.20)  # Absolute speed in m/s.

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._leg_ids, _ = self.robot.find_joints(env.cfg.leg_joint_names)
        self._parking_yaw_threshold = env.cfg.actions.joint_vel.yaw_threshold
        self._slow_error_sum = torch.zeros(self.num_envs, device=self.device)
        self._slow_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._flat_error = torch.zeros(self.num_envs, 2, device=self.device)
        self._flat_count = torch.zeros_like(self._flat_error)
        self._valid_count = torch.zeros_like(self._slow_steps)

    def _update_metrics(self):
        super()._update_metrics()
        slow = torch.linalg.vector_norm(self.vel_command_b[:, :2], dim=1) <= self.slow_forward_range[1]
        slow &= self.vel_command_b[:, 2].abs() < self._parking_yaw_threshold
        slow &= self._env.episode_length_buf > 0
        data = self.robot.data
        error = data.joint_pos[:, self._leg_ids] - data.default_joint_pos[:, self._leg_ids]
        peak = error.abs().amax(dim=1)
        self._slow_error_sum += torch.where(slow, peak, 0.0)
        self._slow_steps += slow

        cfg = self._env.cfg.rewards.feet_contact.params["flat_roll"]
        valid = self._env.episode_length_buf > 0
        level = level_rolling_ground(self._env, cfg["sensor_name"], cfg["max_relief"]) & valid
        cmd = self.vel_command_b
        idle = ~moving_command(cmd, cfg["min_speed"], cfg["yaw_threshold"])
        rolling = ((cmd[:, 0].abs() >= cfg["min_speed"]) & (cmd[:, 0].abs() <= cfg["max_speed"])
                   & (cmd[:, 1].abs() < cfg["lateral_threshold"]) & (cmd[:, 2].abs() < cfg["yaw_threshold"]))
        modes = torch.stack((level & idle, level & rolling), dim=1)
        self._flat_error += torch.where(modes, peak[:, None], 0.0)
        self._flat_count += modes
        self._valid_count += valid

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        extras = super().reset(ids)
        steps = self._slow_steps[ids].sum().item()
        if steps:
            extras["slow_leg_max_abs_error_rad"] = self._slow_error_sum[ids].sum().item() / steps
        self._slow_error_sum[ids] = 0.0
        self._slow_steps[ids] = 0
        total = self._valid_count[ids].sum().item()
        for index, mode in enumerate(("flat_idle", "flat_slow_roll")):
            count = self._flat_count[ids, index].sum().item()
            if total:
                extras[f"{mode}_sample_fraction"] = count / total
            if count:
                extras[f"{mode}_leg_max_abs_error_rad"] = self._flat_error[ids, index].sum().item() / count
        self._flat_error[ids] = 0
        self._flat_count[ids] = 0
        self._valid_count[ids] = 0
        return extras

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        slow = torch.rand(len(ids), device=self.device) < self.slow_forward_ratio
        slow_ids = ids[slow & ~self.is_standing_env[ids]]
        # Respect the configured X range, including forward-only/backward-only overrides.
        minimum, maximum = self.slow_forward_range
        low_x, high_x = self.cfg.ranges.lin_vel_x
        forward = (max(low_x, minimum), min(high_x, maximum))
        backward = (max(low_x, -maximum), min(high_x, -minimum))
        allow_forward = forward[0] <= forward[1]
        allow_backward = backward[0] <= backward[1]
        if not (allow_forward or allow_backward):
            return
        unit = torch.rand(len(slow_ids), device=self.device)
        if allow_forward and allow_backward:
            positive = torch.rand(len(slow_ids), device=self.device) < 0.5
            speed = torch.where(positive, forward[0] + unit * (forward[1] - forward[0]),
                                backward[0] + unit * (backward[1] - backward[0]))
        else:
            low, high = forward if allow_forward else backward
            speed = low + unit * (high - low)
        self.is_heading_env[slow_ids] = False
        self.vel_command_b[slow_ids, 0] = speed
        self.vel_command_b[slow_ids, 1:3] = 0.


class DogW1WallVelocityCommand(DogW1VelocityCommand):
    """越墙和平地共用前进指令分布，墙距仅用于奖励。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.feet, _ = self.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        self.climb_fraction = torch.zeros_like(self.vel_command_b[:, 0])
        # 固定分组，避免越墙和平地回合长度不同导致并行环境比例漂移。
        self.wall_episode = torch.arange(env.num_envs, device=env.device) < round(env.num_envs * env.cfg.wall_episode_fraction)
        self.pending_wall_pose = None
        self.wall_offset = torch.zeros(env.num_envs, 2, device=env.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.climb_fraction[env_ids] = 0.
        cfg = self._env.cfg
        wall = self.wall_episode[env_ids]
        sample = torch.rand_like(self.climb_fraction[env_ids])
        lateral_end = cfg.flat_lateral_fraction
        turn_end = lateral_end + cfg.flat_turn_fraction
        roll_end = turn_end + cfg.flat_roll_fraction
        lateral = ~wall & (sample < lateral_end)
        turn = ~wall & (sample >= lateral_end) & (sample < turn_end)
        roll = ~wall & (sample >= turn_end) & (sample < roll_end)
        self.is_standing_env[env_ids] = ~wall & (sample >= roll_end)
        self.is_heading_env[env_ids] = wall | roll
        sign = torch.where(torch.rand_like(sample) < .5, -1., 1.)
        self.vel_command_b[env_ids, 0] = (wall | roll) * torch.empty_like(sample).uniform_(*cfg.wall_climb_speed_range)
        self.vel_command_b[env_ids, 1] = lateral * sign * torch.empty_like(sample).uniform_(*cfg.flat_lateral_speed_range)
        self.vel_command_b[env_ids, 2] = turn * sign * torch.empty_like(sample).uniform_(*cfg.flat_turn_speed_range)

        # 每次重置按场景原点放置运动学墙，并随机化 x 位置与墙顶高度。平地回合把墙沉到地下。
        obstacle = self._env.scene["WallFront"]
        dx_jitter = getattr(cfg, "wall_x_jitter", 0.)
        dz_jitter = getattr(cfg, "wall_height_jitter", 0.)
        dx = torch.empty_like(sample).uniform_(-dx_jitter, dx_jitter)
        dz = torch.empty_like(dx).uniform_(-dz_jitter, dz_jitter)
        self.wall_offset[env_ids, 0] = dx
        self.wall_offset[env_ids, 1] = dz
        pose = obstacle.data.default_root_state[env_ids, :7].clone()
        pose[:, :3] += self._env.scene.env_origins[env_ids]
        pose[:, 0] += dx
        pose[:, 2] += dz - (~wall) * (cfg.wall_height + .2)
        obstacle.write_root_pose_to_sim(pose, env_ids=env_ids)
        # 全量 reset 后 sim.forward 会覆盖运动学墙的位置，首个控制步重新同步。
        if len(env_ids) == self.num_envs:
            self.pending_wall_pose = (pose, env_ids)

    def _update_command(self):
        super()._update_command()
        cfg = self._env.cfg
        if self.pending_wall_pose is not None:
            pose, ids = self.pending_wall_pose
            self._env.scene["WallFront"].write_root_pose_to_sim(pose, env_ids=ids)
            self.pending_wall_pose = None
        x = self.robot.data.body_pos_w[:, self.feet, 0] - self._env.scene.env_origins[:, None, 0]
        wall_offset = getattr(self, "wall_offset", None)
        wall_x = cfg.wall_x + (wall_offset[:, 0] if wall_offset is not None else 0.)
        near_face = wall_x - cfg.wall_thickness / 2
        # 只给速度跟踪奖励降权，不向策略指令写入墙距或越墙阶段。
        approach = ((near_face - cfg.wall_wheel_radius - x.amax(dim=1)) / cfg.wall_braking_distance).clamp(0., 1.).square()
        self.climb_fraction = (1. - approach) * self.wall_episode
