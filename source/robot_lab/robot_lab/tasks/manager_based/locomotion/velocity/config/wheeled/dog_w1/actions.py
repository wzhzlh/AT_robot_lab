"""Wheel velocity control with zero-speed targets at zero SE(2) command.

Parking only commands a zero wheel-speed target. No upper-layer spring, damping,
or holding torque is added on top of the lower-level velocity loop.
"""

import torch
from isaaclab.envs.mdp.actions import JointVelocityAction, JointVelocityActionCfg
from isaaclab.utils import configclass

from .phase_observations import moving_command


class DogW1WheelVelocityAction(JointVelocityAction):
    """Command zero wheel speed while parked; no auxiliary holding torque."""

    def apply_actions(self):
        cfg = self.cfg
        command = self._env.command_manager.get_command(cfg.command_name)
        moving = moving_command(command, cfg.translation_threshold, cfg.yaw_threshold)
        target = torch.where(moving[:, None], self.processed_actions, torch.zeros_like(self.processed_actions))
        self._asset.set_joint_velocity_target(target, joint_ids=self._joint_ids)


@configclass
class DogW1WheelVelocityActionCfg(JointVelocityActionCfg):
    class_type = DogW1WheelVelocityAction
    command_name: str = "base_velocity"
    translation_threshold: float = 0.05
    yaw_threshold: float = 0.09
