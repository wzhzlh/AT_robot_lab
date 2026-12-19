"""固定图纸六桩。碰撞体、雷达与奖励共用图纸尺寸。"""

import torch
from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from .actions import DogW1WheelVelocityAction
from .stones_balance import guard_knees
from .stones_layout import STONE_SIZE, PLATFORM_SIZE, END_X, HEIGHT
from .stones_perception import FIXED_TOPS, FixedTarget
from .stones_ppo import StonesCommand, StonesPPOEnvCfg, command


def stone_centers(env):
    return command(env).centers.flatten(1)


class SingleSwingAction(JointPositionAction):
    """普通六桩独立执行保护，保持原始策略动作维度、轮速及平地动作。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = self._asset.data.joint_names
        self.knees = [names.index(f"{leg}_calf_joint") for leg in ("FL", "FR", "RL", "RR")]
        self.cols = [self._joint_ids.index(j) for j in self.knees]

    def apply_actions(self):
        cmd = command(self._env)
        target = self.processed_actions.clone()
        # 用最近控制周期载荷避免接触抖动，持续失载时才限制缩腿。
        history = self._env.scene["contact_forces"].data.net_forces_w_history
        load = history[:, :, cmd.contacts, 2]
        swing = cmd.target[:, :4].bool()
        recent = load.amax(1)
        # 支撑轮被动卸载时，先限制继续屈膝，避免动作保护干扰正常的承重调节。
        # 支撑轮持续失载才干预，仍在承重的腿保留姿态调节能力。
        missing = ~((recent > 2.) | swing).all(1)
        target[:, self.cols] = guard_knees(
            target[:, self.cols], self._asset.data.joint_pos[:, self.knees],
            cmd.plan.side, ~cmd.flat & missing, swing, recent)
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)


class RelayWheelAction(DogW1WheelVelocityAction):
    """后轮接替时限制支撑轮转速，保留策略输出方向和低速滚动。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        order = ("FL", "FR", "RL", "RR")
        self.leg_order = [order.index(self._asset.data.joint_names[j][:2]) for j in self._joint_ids]
        self.front_mask = torch.tensor([i < 2 for i in self.leg_order], device=env.device)

    def velocity_target(self):
        target = super().velocity_target()
        cmd = command(self._env)
        # 留出轮子沿桩顶滚动的速度范围。即将起摆的轮子在卸载前减速。
        active = ~cmd.flat & (cmd.plan.index < len(cmd.plan.order))
        swing = cmd.target[:, self.leg_order].bool()
        rolling = target.clamp(-5.1, 5.1)
        # 后轮接替时限制前轮反转，保留少量倒滚调姿。按真实电机方向换算。
        front_hold = (cmd.plan.active & (cmd.plan.leg >= 2))[:, None] & self.front_mask
        side = cmd.plan.side[self.leg_order]
        rolling = torch.where(front_hold, side*(side*rolling).clamp(-.35, 3.2), rolling)
        # 提前发布目标只用于移重，接近起摆里程才减速。
        step = cmd.plan.index.clamp_max(len(cmd.plan.order)-1)
        x = cmd.robot.data.root_pos_w[:, 0] - self._env.scene.env_origins[:, 0]
        near = x >= cmd.plan.knots[step, 0] - .065
        # 后轮从起台跟进时可能明显滞后，按与换步相同的编码器近似判断是否接近起摆点。
        data = cmd.robot.data
        error = cmd.plan.reach_error(data.root_pos_w - self._env.scene.env_origins,
                                     data.heading_w, data.joint_pos[:, cmd.thigh_ids],
                                     data.joint_pos[:, cmd.calf_ids])
        stride = cmd.plan.knots[step, 3] - cmd.plan.knots[step, 2]
        ready = (cmd.plan.leg < 2) | (error + stride >= -.045)
        braking = swing & (near & ready & ~cmd.plan.air)[:, None]
        limited = torch.where(braking, target.clamp(-.8, .8), torch.where(swing, target, rolling))
        return torch.where(active[:, None], limited, target)


class FixedStonesCommand(StonesCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.lidar.fixed_platforms = True
        self.plan = FixedTarget(self.num_envs, self.device)
        self.plan.enabled = ~self.flat
        self.centers = self.plan.points[:6].expand(self.num_envs, -1, -1).clone()
        self.centers[self.flat] = 0.
        self.curriculum_limit = self.level = 2
        self.encoder_gate = True
        self.end_hold_best = self.best.clone()
        self.focus_step = -1
        self.swing_best = self.best[:, None].repeat(1, len(self.plan.order))
        self.roll_best = torch.zeros_like(self.swing_best)
        self.touch_best = torch.zeros_like(self.swing_best)
        self.clear_best = torch.zeros_like(self.swing_best)
        # FL、FR、RL、RR 对应其余三只轮的逆时针索引。
        self.stance_ids = torch.tensor([[2,3,1], [0,2,3], [0,3,1], [0,2,1]], device=self.device)
        self.balance_best = torch.zeros_like(self.swing_best)
        self.steady_best = torch.zeros_like(self.swing_best)
        self.previous_top = self.supported[:, :, 8:14].clone()
        self.covered = self.previous_top.any(1)
        for key in ("rear_stones", "covered_count", "balance_cost", "landing_bonus", "full_course", "unsafe_swing_s"):
            self.metrics[key] = self.best.clone()

    def _layout(self, ids):
        self.end_hold_best[ids] = 0.
        self.roll_best[ids] = 0.
        self.swing_best[ids] = self.touch_best[ids] = self.clear_best[ids] = 0.
        self.balance_best[ids] = self.steady_best[ids] = 0.
        self.previous_top[ids] = False
        self.covered[ids] = False
        origins = self._env.scene.env_origins[ids]
        stone = ~self.flat[ids]
        selected = ids[stone]
        pose = self.robot.data.root_state_w[selected, :7].clone()
        pose[:, :3] = origins[stone] + pose.new_tensor([0., 0., .55])
        pose[:, 3:] = pose.new_tensor([1., 0., 0., 0.])
        if len(selected):
            self.robot.write_root_pose_to_sim(pose, env_ids=selected)
        self.best[ids] = self.anchor[ids] = 0.
        self.box[ids, :, 3:] = -2.
        self.box[selected, :2, 3] = self.box[selected, 8:14, 3] = 0.
        self.box[selected, 1, 0] = END_X
        self.box[selected, 8:14, :2] = self.centers[selected, :, :2]
        self.box[ids, :, 4] = self.box[ids, :, 3] + HEIGHT
        self.box[ids, :2, 2] = PLATFORM_SIZE
        self.box[ids, 8:14, 2] = STONE_SIZE
        if self.mid_envs and not self.evaluating:
            self._mid_start(ids)
        for i, logical in enumerate((0, 1, 8, 9, 10, 11, 12, 13)):
            obj = self._env.scene[f"support_{i}"]
            state = obj.data.default_root_state[ids, :7].clone()
            state[:, :3] = origins + self.box[ids, logical][:, [0, 1, 3]]
            state[:, 2] += HEIGHT/2
            obj.write_root_pose_to_sim(state, env_ids=ids)
        self.speed[selected] = self._env.cfg.stone_speed
        self.vel_command_b[selected] = 0.
        self.vel_command_b[selected, 0] = self.speed[selected]
        self.lidar.gap[selected] = .60
        self.lidar.exit[selected] = 2.50


@configclass
class FixedStonesEnvCfg(StonesPPOEnvCfg):
    stones_level = 2
    stone_speed: float = .39
    support_sizes = (PLATFORM_SIZE,)*2 + (STONE_SIZE,)*6

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = FixedStonesCommand
        self.actions.joint_pos.class_type = SingleSwingAction
        self.actions.joint_vel.class_type = RelayWheelAction
        self.stones_elevation_contract["fixed_tops_m"] = [list(p) for p in FIXED_TOPS]
        critic = self.observations.critic
        target = critic.single_target
        del critic.single_target
        critic.stone_centers = ObservationTermCfg(func=stone_centers)
        critic.single_target = target
