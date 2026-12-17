"""Isaac Lab 感知落脚学生。仅在专用评估环境内接管两项动作。"""

import torch
from isaaclab.utils.math import quat_apply

from robot_lab.him.foothold import WheelPlanner


class FootholdController:
    """环境 reset 后创建。每次 env.step 前调用 observe，物理子步自动更新接触和电机。"""

    def __init__(self, raw, model, lidar_offset):
        self.model = model
        self.offset = lidar_offset
        cmd = raw.command_manager.get_term("base_velocity")
        robot = raw.scene["robot"]
        self.data = data = robot.data
        legs = raw.action_manager.get_term("joint_pos")
        sensor = raw.scene.sensors["contact_forces"]
        contacts = sensor.find_bodies([leg + "_foot" for leg in ("FL", "FR", "RL", "RR")], preserve_order=True)[0]
        self.origin = origin = data.root_pos_w.clone()
        self.planner = student = WheelPlanner(len(origin), origin.device)
        self.speed = desired = origin.new_zeros(len(origin))
        bypass = desired.bool()
        if legs.cfg.planner_support_action_scale != 0:
            raise ValueError("独立感知学生需要关闭教师动作残差")

        def motor():
            foot = data.body_pos_w[:, legs._feet] - origin[:, None]
            contact = sensor.data.net_forces_w[:, contacts, 2] > 2.0
            x, px, lift, vx, lat, park = student.step(foot, contact, desired, raw.physics_dt)
            # 用承重轮估计局部轮心高度，禁止用平台的绝对高度作控制输入。
            z = foot[:, :, 2]
            ground = (z * contact).sum(1) / contact.sum(1).clamp_min(1)
            error = torch.where(contact.any(1)[:, None], z - ground[:, None], 0.0)
            target = legs.track_wheels(
                x,
                px,
                lift,
                vx,
                origin,
                student.side,
                student.entered.all(1),
                park,
                bypass,
                lat,
                error,
            )
            robot.set_joint_position_target(target, joint_ids=legs._joint_ids)
            cmd.physics_ticks += 1

        legs.apply_actions = motor
        # 所有环境使用同一套轮速控制，无需读取平地分组真值。
        drive = raw.action_manager.get_term("joint_vel")

        def wheel_target():
            limit = drive.cfg.stone_max_wheel_speed
            return (
                cmd.wheel_velocity[:, drive._wheel_order]
                .clamp(-limit, limit)
                .masked_fill((cmd.park | student.brake)[:, None], 0.0)
            )

        drive.velocity_target = wheel_target

    def observe(self, grid, reset, speed):
        self.speed.copy_(torch.where(speed > 0.05, 0.39, 0.0))
        self.origin[reset] = self.data.root_pos_w[reset]
        location = (
            self.data.root_pos_w - self.origin + quat_apply(self.data.root_quat_w, self.offset.expand(len(grid), 3))
        )
        self.planner.observe(grid, self.model(grid), location[:, :2], self.data.heading_w, reset)
