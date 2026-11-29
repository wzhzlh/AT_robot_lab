"""DogW1 command semantics: stopping means zero translation AND zero yaw."""

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand


STOP_COMMAND_PARAMS = {
    "command_name": "base_velocity",
    "translation_threshold": 0.05,
    "yaw_threshold": 0.05,
}


def moving_command(command, translation_threshold=0.05, yaw_threshold=0.05):
    return ((torch.linalg.vector_norm(command[:, :2], dim=-1) >= translation_threshold)
            | (command[:, 2].abs() >= yaw_threshold))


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

    slow_forward_ratio = 0.20  # Fraction of non-standing commands.
    slow_forward_range = (0.05, 0.20)  # Absolute speed in m/s.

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
