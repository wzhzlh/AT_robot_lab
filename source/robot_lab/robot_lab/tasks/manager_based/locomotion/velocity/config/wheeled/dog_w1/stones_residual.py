"""固定六桩的单步接触门控、轮端阻抗执行与单策略 PPO 残差。"""

import torch
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from .actions import DogW1PlannedJointPositionAction, DogW1WheelVelocityAction
from .stones_fixed import FixedStonesCommand, FixedStonesEnvCfg
from .stones_planner import SETTLE_S, STOP_X, braking_profile


class ResidualStonesCommand(FixedStonesCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.encoder_gate = False
        self.foot_ids = torch.tensor(self.feet, device=self.device)
        self.travel = self.best.clone()
        self.wheel_velocity = torch.zeros_like(self.support_frames[:, :, 0], dtype=torch.float)
        self.park = self.flat.clone()
        self.impedance = self.best.new_tensor([1000., 1000., 1300.]).view(1, 1, 3)
        self.joint_damping = .38
        self.forward_shift = .05
        self.lateral_shift = .05
        self.entry_shift = .018
        self.contact_k = 1000.
        self.contact_d = 12.
        # 从起台中心出发，前后轮从默认站姿滚动到图纸起摆点。
        self.plan.course.roll_start = 0.
        self.plan.course.first = self.best.new_tensor([.257, .257, -.257, -.257])

    def _layout(self, ids):
        super()._layout(ids)
        self.travel[ids] = -SETTLE_S * self.speed[ids]
        self.park[ids] = False
        self.wheel_velocity[ids] = 0.


class ResidualJointAction(DogW1PlannedJointPositionAction):
    def apply_actions(self):
        cmd = self._env.command_manager.get_term("base_velocity")
        plan = cmd.plan
        limit = plan.travel_limit().clamp_max(STOP_X + .50)
        dt = self._env.physics_dt
        x, _ = braking_profile(cmd.travel.clamp_min(0.))
        cmd.travel = torch.minimum(cmd.travel + dt*cmd.speed, limit)
        ahead, _ = braking_profile(cmd.travel.clamp_min(0.))
        px, lift, _ = plan.course.path(x)
        vx = (plan.course.path(ahead)[0] - px)/dt
        # 在后轮抬起前逐渐将机身推向另一侧，落地后逐渐回正。
        rear = plan.course.knots[2:, :, 0]
        weight = (1. - ((x[:, None, None] - rear - .02)/.19).abs()).clamp_min(0.)
        cmd.shift_x = cmd.forward_shift * weight.sum((1,2))[:, None]
        cmd.shift_y = cmd.lateral_shift * (weight[:, 0] - weight[:, 1]).sum(1, keepdim=True)
        # 左后轮首次登台时，两只前轮都已上台，增加横向移重以稳定右前轮。
        cmd.shift_y += self._env.cfg.exit_shift * weight[:, 0, -1:]
        first = (1. - ((x[:, None] - plan.knots[:2, 0] - .03)/.12).abs()).clamp_min(0.)
        cmd.shift_x -= cmd.entry_shift * first.sum(1, keepdim=True)
        cmd.shift_y += cmd.entry_shift * (first[:, :1] - first[:, 1:])
        origins = self._env.scene.env_origins
        height_error = cmd.robot.data.body_pos_w[:, cmd.feet, 2] - origins[:, 2:3] - .2765
        target = self.track_wheels(x, px, lift, vx, origins, plan.side, x >= .32,
                                   cmd.travel > STOP_X + .47, cmd.flat,
                                   height_error=height_error, impedance=cmd.impedance)
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)


@configclass
class ResidualStonesEnvCfg(FixedStonesEnvCfg):
    stone_speed: float = .325
    support_preload: float = 23.
    front_swing_preload: float = 5.
    support_share: float = .78
    exit_shift: float = .035

    def __post_init__(self):
        super().__post_init__()
        self.viewer.eye = (1.22, -3.65, 2.12)
        self.viewer.lookat = (1.55, 0., .25)
        self.commands.base_velocity.class_type = ResidualStonesCommand
        self.actions.joint_pos.class_type = ResidualJointAction
        self.actions.joint_pos.planner_single_leg = True
        self.actions.joint_pos.planner_support_action_scale = .10
        self.actions.joint_pos.planner_tilt = .30
        self.actions.joint_pos.planner_pitch_damping = 2.
        self.actions.joint_pos.planner_roll_feedback = -10.
        self.actions.joint_pos.planner_contact_min = 18.
        self.actions.joint_pos.planner_contact_gain = .5
        self.actions.joint_vel.class_type = DogW1WheelVelocityAction
        self.actions.joint_vel.stone_max_wheel_speed = 12.
        self.actions.joint_vel.stone_wheel_residual_scale = .04
        # 与原六桩任务的接触材料、质量扰动范围保持一致。
        for i in range(len(self.support_sizes)):
            spawn = getattr(self.scene, f"support_{i}").spawn
            spawn.visual_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(.29, .5, .35) if i < 2 else (.78, .53, .15))
            spawn.physics_material = sim_utils.RigidBodyMaterialCfg(
                static_friction=1., dynamic_friction=1.)
        self.events.randomize_rigid_body_material.params.update(
            static_friction_range=(.8, 1.), dynamic_friction_range=(.7, .9), restitution_range=(0., .05))
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-.25, .25)
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (.9, 1.1)
