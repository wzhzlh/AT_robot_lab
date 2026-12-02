"""DogW1 command semantics: stopping means zero translation AND zero yaw."""

import torch

from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rewards import level_rolling_ground
from .phase_observations import moving_command
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand


class DogW1VelocityCommand(UniformThresholdVelocityCommand):
    def _update_command(self):
        # Preserve heading and pure-yaw commands. The upstream is_standing_env
        # mask, rather than translation magnitude, defines sampled full stops.
        UniformVelocityCommand._update_command(self)



class DogW1FlatVelocityCommand(DogW1VelocityCommand):
    """Include dedicated forward/backward samples in flat training."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        straight = torch.rand(len(env_ids), device=self.device) < 0.25
        straight_ids = env_ids[straight & ~self.is_standing_env[env_ids]]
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
