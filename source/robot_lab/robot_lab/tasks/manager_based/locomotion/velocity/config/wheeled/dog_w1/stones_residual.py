"""固定六桩的里程换步、轮端阻抗执行与单策略 PPO 残差。"""

import torch
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from .actions import DogW1PlannedJointPositionAction, DogW1WheelVelocityAction
from .stones_fixed import FixedStonesCommand, FixedStonesEnvCfg
from .stones_layout import START_X
from .stones_planner import SETTLE_S, STOP_X, braking_profile


class ResidualStonesCommand(FixedStonesCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.foot_ids = torch.tensor(self.feet, device=self.device)
        # 200 Hz 定位队列按环境独立维护，单轮目标与地图输入共用最新到达的样本。
        self.lidar_pose = self.target[:, :4].clone()
        self.pose_history = self.lidar_pose[:, None].repeat(1, env.cfg.lidar_delay_ticks + 1, 1)
        self.pose_delay = self.rows.clone().zero_()
        self.pose_bias = torch.zeros_like(self.lidar_pose)
        self.pose_drift = torch.zeros_like(self.lidar_pose[:, :3])
        self.pose_std = self.best.new_tensor(env.cfg.lidar_xyz_std)
        self.bias_limit = self.best.new_tensor(env.cfg.lidar_bias_limit)
        self.travel = self.best.clone()
        self.wheel_velocity = torch.zeros_like(self.support_frames[:, :, 0], dtype=torch.float)
        self.park = self.flat.clone()
        self.impedance = self.best.new_tensor([1000., 1000., 1300.]).view(1, 1, 3)
        self.swing_outward = self.best.new_tensor(env.cfg.swing_outward)
        self.joint_damping = .38
        self.shift_z = 0.
        self.forward_shift = .05
        self.lateral_shift = env.cfg.lateral_shift
        self.entry_shift = .018
        self.contact_k = 1000.
        self.contact_d = env.cfg.contact_d

    def sample_lidar(self):
        data = self.robot.data
        xyz = data.root_pos_w - self._env.scene.env_origins
        cfg = self._env.cfg
        self.pose_drift.add_(torch.randn_like(xyz) * cfg.lidar_walk_std).clamp_(
            -cfg.lidar_drift_limit, cfg.lidar_drift_limit)
        sample = torch.cat((xyz, data.heading_w[:, None]), dim=1) + self.pose_bias
        sample[:, :3] += self.pose_drift + torch.randn_like(xyz) * self.pose_std
        self.pose_history = self.pose_history.roll(1, dims=1)
        self.pose_history[:, 0] = sample
        self.lidar_pose = self.pose_history[self.rows, self.pose_delay]

    def _layout(self, ids):
        super()._layout(ids)
        self.travel[ids] = START_X - SETTLE_S * self.speed[ids]
        self.park[ids] = False
        self.wheel_velocity[ids] = 0.


class ResidualJointAction(DogW1PlannedJointPositionAction):
    def apply_actions(self):
        cmd = self._env.command_manager.get_term("base_velocity")
        # 第一个子步使用发布单步时的样本，其余物理步更新定位。
        if (self._env._sim_step_counter - 1) % self._env.cfg.decimation:
            cmd.sample_lidar()
        plan = cmd.plan
        limit = plan.travel_limit().clamp_max(STOP_X + .50)
        dt = self._env.physics_dt
        x, _ = braking_profile(cmd.travel.clamp_min(START_X))
        cmd.travel = torch.minimum(cmd.travel + dt*cmd.speed, limit)
        ahead, _ = braking_profile(cmd.travel.clamp_min(START_X))
        px, lift, index = plan.course.path(x)
        # 每轮前三次上桩，第 4 次上终台和停车时不补偿。补偿随摆幅退出，不推支撑轮。
        offset = cmd.swing_outward[plan.course.rows, index]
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
        height_error += cmd.lidar_pose[:, 2:3] - (cmd.robot.data.root_pos_w[:, 2:3] - origins[:, 2:3])
        end = plan.knots[plan.index.clamp_max(len(plan.order) - 1), 1]
        target = self.track_wheels(x, px, lift, vx, origins, plan.side, x >= .32,
                                   cmd.travel > STOP_X + .47, cmd.flat,
                                   height_error=height_error, impedance=cmd.impedance, outward=offset,
                                   landing=plan.active & (x >= end - .001))
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)


@configclass
class ResidualStonesEnvCfg(FixedStonesEnvCfg):
    lidar_xyz_std: tuple = (.002, .0025, .002)
    lidar_bias_limit: tuple = (.005, .005, .005, .005235987756)
    lidar_drift_limit: float = .003
    lidar_walk_std: float = .00005
    lidar_delay_ticks: int = 3
    start_xy_yaw: tuple = (.02, .02, .05235987756)
    # FL、FR、RL、RR 各轮第 1 至 3 次上桩、登台、停车时的外展前馈（m）。
    swing_outward: tuple = ((.010, .014, .014, 0., 0.), (.010, .014, .014, 0., 0.),
                            (.010, .017, .017, 0., 0.), (.017, .017, .017, 0., 0.))
    stone_speed: float = .26
    support_preload: float = 28.
    front_swing_preload: float = 5.
    support_share: float = .85
    # 支撑轮侧向移重幅值（m），左后轮登台时叠加终台补偿。
    lateral_shift: float = .065
    exit_shift: float = .032
    contact_d: float = 20.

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
