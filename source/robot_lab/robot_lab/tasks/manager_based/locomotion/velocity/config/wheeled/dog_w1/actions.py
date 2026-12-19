"""Wheel velocity control with zero-speed targets at zero SE(2) command.

Parking only commands a zero wheel-speed target. No upper-layer spring, damping,
or holding torque is added on top of the lower-level velocity loop.
"""

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg, JointVelocityAction, JointVelocityActionCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .phase_observations import moving_command
from .stones_goal_math import front_support_correction
from .stones_planner import CLEARANCE, STOP_X, WHEEL_Z, braking_profile


class DogW1PlannedJointPositionAction(JointPositionAction):
    """梅花桩采用足端逆运动学、支撑力前馈和 Teacher 残差，平地保持原动作。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not cfg.planner_single_leg:
            return
        legs = ("FL", "FR", "RL", "RR")
        names = self._asset.data.joint_names
        ids = [[names.index(f"{leg}_{part}_joint") for part in ("hip", "thigh", "calf")] for leg in legs]
        self._legs = torch.tensor(ids, device=self.device)
        self._columns = torch.tensor([[self._joint_ids.index(j) for j in row] for row in ids], device=self.device)
        self._wheels = [names.index(f"{leg}_foot_joint") for leg in legs]
        self._feet, _ = self._asset.find_bodies([f"{leg}_foot" for leg in legs], preserve_order=True)
        self._identity = torch.eye(3, device=self.device)
        self._hold = torch.zeros(env.num_envs, 4, 3, device=self.device)

    def apply_actions(self):
        if not self.cfg.planner_single_leg:
            if self.cfg.direct_stones:
                self._env.command_manager.get_term("base_velocity").physics_ticks += 1
            return super().apply_actions()
        self._asset.set_joint_position_target(self.teacher_target(), joint_ids=self._joint_ids)
        self._env.command_manager.get_term("base_velocity").physics_ticks += 1

    def teacher_target(self):
        """原教师按既有轨迹计算完整位置标签。"""
        cmd = self._env.command_manager.get_term("base_velocity")
        planner = cmd.planner
        ref = cmd.reference_x()
        x, speed_ratio = braking_profile(ref)
        px, lift, _ = planner.path(x)
        ahead = planner.path((x + .001).clamp_max(STOP_X))[0]
        vx = (ahead - px) * 1000 * (cmd.speed * speed_ratio)[:, None]
        origins = self._env.scene.env_origins
        return self.track_wheels(x, px, lift, vx, origins, planner.side, x >= planner.knots[0, 2, 0],
                                 ref > STOP_X + .47, cmd.flat)

    def track_wheels(self, x, px, lift, vx, origins, side, enable_support, park, bypass, lateral=None,
                     height_error=None, impedance=None):
        """共享的足端跟踪器。上层提供各轮参考位置、抬升比例和滚动速度。"""
        cmd = self._env.command_manager.get_term("base_velocity")
        data = self._asset.data
        pos = data.root_pos_w - origins
        feet = data.body_pos_w[:, self._feet] - origins[:, None]
        rel = feet - pos[:, None]
        dx = px - x[:, None]
        swing = (lift * 4).clamp_max(1)
        yaw = data.heading_w[:, None]
        gravity = data.projected_gravity_b
        # 摆动时对准世界系落点，支撑时通过髋关节调节机身横移。
        goal = torch.stack((
            dx + side * .21 * yaw * swing,
            side * .202 + pos[:, 1:2] * (.5 - 1.5 * swing) - swing * dx * yaw,
            -.17 + CLEARANCE * lift + self.cfg.planner_tilt * (dx * gravity[:, :1] + side * .21 * gravity[:, 1:2]),
        ), dim=2)
        if impedance is not None:
            # 支撑轮向移重方向的反侧推地，摆动轮保持原图纸目标。
            goal[:, :, 0] -= (1. - swing)*cmd.shift_x
            goal[:, :, 1] += (1. - swing)*cmd.shift_y
        if lateral is not None:
            goal[:,:,1] += lateral
        quat = data.root_quat_w[:, None].expand(-1, 4, -1)
        error = quat_apply(quat.reshape(-1, 4), goal.reshape(-1, 3)).view_as(rel) - rel

        # 浮基雅可比前六列对应机身。每轮只取同腿的三个电机。
        view = self._asset.root_physx_view
        columns = (self._legs + 6)[None, :, None].expand(len(x), 4, 3, 3)
        jac = view.get_jacobians()[:, self._feet, :3].gather(3, columns)
        jt = jac.transpose(-1, -2)
        if impedance is None:
            dq = (jt @ torch.linalg.solve_ex(jac @ jt + .003 * self._identity, error[..., None])[0]).squeeze(-1)
            feedback = dq * 85
        else:
            # 轮端虚拟弹簧，经物理引擎提供的雅可比转置映射为关节力矩，不做位置逆解。
            force = impedance * error
            feedback = (jt @ force[..., None]).squeeze(-1)

        # 分配约 17.4 kg 的整机重量，同时平衡俯仰和侧倾力矩，摆动轮逐步卸载。
        # 前进时将合力作用点放在根坐标前方 25 mm，降低后轮换步时的仰翻风险。
        balance = torch.stack((torch.ones_like(lift), rel[:, :, 0] - .025, rel[:, :, 1]), dim=1)
        weighted = balance.transpose(1, 2) * (1 - 5 * lift).clamp_min(.001)[..., None]
        inverse = torch.linalg.inv_ex(balance @ weighted + .001 * self._identity)[0]
        tx = (self.cfg.planner_pitch_damping * data.root_ang_vel_b[:, 1]).clamp(-15., 15.)
        ty = (self.cfg.planner_roll_feedback * gravity[:, 1]).clamp(-15., 15.)
        wrench = torch.stack((torch.full_like(tx, 171.), tx, ty), dim=1)[..., None]
        load = (weighted @ inverse @ wrench).squeeze(-1).clamp(0., 111.)
        # 后轮换桩时对角前轮可能被动卸载。只修正 FL、FR 的支撑段，保留摆动净空。
        if height_error is None:
            height_error = feet[:,:,2] - WHEEL_Z
        load[:, :2] += enable_support[:, None] * front_support_correction(
            height_error[:, :2], data.body_lin_vel_w[:, self._feet[:2], 2], lift[:, :2]
        )
        if impedance is not None:
            # 支撑轮上行时提前施加向下的阻尼，摆动轮不参与。附加载荷限制在电机可承受范围内。
            vz = data.body_lin_vel_w[:, self._feet, 2]
            correction = (cmd.contact_k * (height_error - .001) + cmd.contact_d * vz).clamp(0., 45.)
            load += (lift == 0.) * correction
            # 轮端弹簧可能抵消向下的前馈。只给支撑轮补足缺口，并从其余支撑轮按余量分摊。
            cfg = self._env.cfg
            stance = (lift == 0.) & (lift.amax(1, keepdim=True) > 0.)
            # 轨迹已到落点时，轮子仍可能悬空。首次承重后撤去补偿，换步仍需连续确认。
            requested = cmd.target[:, :4].bool()
            end = cmd.plan.knots[cmd.plan.index.clamp_max(len(cmd.plan.order) - 1), 1]
            landing = cmd.plan.active & (x >= end - .001) & (cmd.plan.stable == 0)
            stance |= landing[:, None] & ~requested
            if cfg.support_preload > 0.:
                preload = cfg.support_preload + cfg.front_swing_preload * requested[:, :2].any(1, keepdim=True)
                deficit = stance * (preload - load + force[:, :, 2]).clamp(0., 55.)
                spare = stance * (load - force[:, :, 2] - preload).clamp_min(0.)
                load += deficit - cfg.support_share * deficit.sum(1, keepdim=True) * spare / spare.sum(1, keepdim=True).clamp_min(10.)
            # 按实测接触力补足摆动期间支撑轮的下压力缺口，避免对角支撑轮瞬时失载。
            if self.cfg.planner_contact_gain > 0.:
                meas = self._env.scene["contact_forces"].data.net_forces_w[:, cmd.contacts, 2]
                load += stance * (self.cfg.planner_contact_min - meas).clamp(0., 40.) * self.cfg.planner_contact_gain
        compensation = view.get_gravity_compensation_forces()[:, 6:][:, self._legs]
        torque = compensation - jac[:, :, 2] * load[..., None]
        damping = .65 if impedance is None else cmd.joint_damping
        torque += feedback.clamp(-15, 15) - data.joint_vel[:, self._legs] * damping
        # 通过原有带延迟 PD 电机执行，25 为标称位置增益，保留原力矩饱和及随机化。
        residual = self.processed_actions[:, self._columns] - data.default_joint_pos[:, self._legs]
        planned = data.joint_pos[:, self._legs] + torque / 25.
        planned += self.cfg.planner_support_action_scale * (.15 * torch.tanh(residual / .15))
        # 在停车后对关节目标取滑动平均，再锁定站姿，避免持续追踪微小接触噪声。
        self._hold = torch.where(park[:, None, None], self._hold, .93 * self._hold + .07 * planned)
        planned = torch.where(park[:, None, None], self._hold, planned)
        target = self.processed_actions.clone()
        target[:, self._columns] = torch.where(bypass[:, None, None], target[:, self._columns], planned)


        # 轮速跟踪轮心轨迹，补偿小腿转动及航向偏差。速度动作项随后按关节名重排。
        speed = side * (yaw * 2.6 + data.root_ang_vel_b[:, 2:3] * .14) + vx.clamp(0, .42)
        speed += 9 * (px - feet[:, :, 0]) + 2 * (x - pos[:, 0])[:, None]
        omega = data.body_ang_vel_w[:, self._feet, 1] - side * data.joint_vel[:, self._wheels]
        cmd.wheel_velocity = side * (speed / self._env.cfg.actions.joint_vel.stone_wheel_radius - omega)
        cmd.park = park
        return target


@configclass
class DogW1PlannedJointPositionActionCfg(JointPositionActionCfg):
    class_type = DogW1PlannedJointPositionAction
    planner_single_leg: bool = False
    direct_stones: bool = False
    planner_support_action_scale: float = 0.0
    planner_tilt: float = -0.05
    planner_pitch_damping: float = 0.0
    planner_roll_feedback: float = 0.0
    planner_contact_min: float = 0.0
    planner_contact_gain: float = 0.0


class DogW1WheelVelocityAction(JointVelocityAction):
    """Command zero wheel speed while parked; no auxiliary holding torque."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.stone_max_wheel_speed is not None:
            order = ("FL", "FR", "RL", "RR")
            self._wheel_order = [order.index(self._asset.data.joint_names[j][:2]) for j in self._joint_ids]

    def apply_actions(self):
        self._asset.set_joint_velocity_target(self.velocity_target(), joint_ids=self._joint_ids)

    def velocity_target(self):
        cfg = self.cfg
        command = self._env.command_manager.get_command(cfg.command_name)
        moving = moving_command(command, cfg.translation_threshold, cfg.yaw_threshold)
        target = torch.where(moving[:, None], self.processed_actions, torch.zeros_like(self.processed_actions))
        max_speed = getattr(cfg, "stone_max_wheel_speed", None)
        if max_speed is not None:
            command_term = self._env.command_manager.get_term(cfg.command_name)
            stone_group = ~command_term.flat
            feedforward = command_term.wheel_velocity[:, self._wheel_order]
            residual = self.processed_actions.clamp(-5., 5.) * cfg.stone_wheel_residual_scale
            stone_target = feedforward + residual
            stone_target = stone_target.masked_fill(command_term.park[:, None], 0.)
            target = torch.where(stone_group[:, None], stone_target.clamp(-max_speed, max_speed), target)
        return target


@configclass
class DogW1WheelVelocityActionCfg(JointVelocityActionCfg):
    class_type = DogW1WheelVelocityAction
    command_name: str = "base_velocity"
    translation_threshold: float = 0.05
    yaw_threshold: float = 0.09
    stone_max_wheel_speed: float | None = None
    stone_wheel_radius: float = 0.0765
    stone_wheel_residual_scale: float = 0.15
