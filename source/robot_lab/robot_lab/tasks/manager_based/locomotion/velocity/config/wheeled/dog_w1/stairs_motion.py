"""DogW1 上阶课程。地形射线仅用于训练奖励。"""
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import RayCaster

from robot_lab.terrain_raycast import raycast_mesh
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import StairsVelocityCommand


class WheelStairsCommand(StairsVelocityCommand):
    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # 倒金字塔起点低于零面，平地原点为零。直接读取实际地块，兼容随机回放。
        flat = self._env.scene.env_origins[:, 2].abs() < 1e-4
        self._env._stair_flat_mask = flat
        super()._resample_command(ids)
        stairs = ids[~flat[ids]]
        self.vel_command_b[stairs, 0] = self.vel_command_b[stairs, 0].abs()
        self._travel_direction[stairs, 0] = 1.0

        ids = ids[flat[ids]]
        mode = torch.rand(len(ids), device=self.device)
        sign = torch.where(torch.rand_like(mode) < .5, -1., 1.)
        speed = sign * (.3 + .45 * torch.rand_like(mode))
        self.vel_command_b[ids, 0] = speed * (mode < .45)
        self.vel_command_b[ids, 1] = speed * .65 * ((mode >= .45) & (mode < .70))
        self.vel_command_b[ids, 2] = speed * 1.4 * ((mode >= .70) & (mode < .95))
        self.is_standing_env[ids] = mode >= .95


class WheelStairsMotion(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = [leg + "_foot" for leg in ("FR", "FL", "RR", "RL")]
        robot = env.scene["robot"]
        self.feet, _ = robot.find_bodies(names, preserve_order=True)
        self.sensor = env.scene.sensors["contact_forces"]
        self.ids, _ = self.sensor.find_bodies(names, preserve_order=True)
        self.wheels, _ = robot.find_joints(env.cfg.wheel_joint_names, preserve_order=True)
        self.legs, _ = robot.find_joints(env.cfg.leg_joint_names, preserve_order=True)
        self.sign = torch.tensor([-1., 1., -1., 1.], device=env.device)
        self.mesh_path = env.scene.sensors["height_scanner_base"].cfg.mesh_prim_paths[0]

    def __call__(self, env):
        data = env.scene["robot"].data
        cmd = env.command_manager.get_command("base_velocity")
        vx = cmd[:, 0]
        contact = self.sensor.data.current_contact_time[:, self.ids] > 0
        wheel_speed = data.joint_vel[:, self.wheels] * self.sign * .0765
        # 分别探测每个轮心下方和前方 16 cm，只有临近立面的腿获得抬升奖励。
        feet = data.body_pos_w[:, self.feet]
        starts = torch.cat((feet, feet), dim=1)
        starts[:, 4:, 0] += .16
        starts[:, :, 2] += .5
        down = torch.zeros_like(starts)
        down[:, :, 2] = -1.
        hits = raycast_mesh(starts, down, mesh=RayCaster.meshes[self.mesh_path], max_dist=1.5)[0]
        ground, ahead = hits[..., 2].chunk(2, dim=1)
        rise = torch.nan_to_num(ahead - ground, nan=0., posinf=0., neginf=0.)
        obstacle = (rise > .025) & (rise < .23) & (vx[:, None] > .05)
        height = (feet[..., 2] - ground - .0765).clamp(0., .35)
        lift = torch.exp(-((height - rise - .025) / .055).square())
        progress = (data.root_lin_vel_b[:, 0] * vx.sign() / vx.abs().clamp_min(.2)).clamp(0., 1.)
        roll = torch.exp(-((wheel_speed - vx[:, None]) / .35).square()) * contact
        leg_motion = data.joint_vel[:, self.legs].reshape(-1, 4, 3).square().mean(2)
        steady = torch.exp(-leg_motion * .4) * contact
        reward = torch.where(obstacle, lift * (.25 + .75 * progress[:, None]), steady)
        reward = reward.mean(1) + roll.mean(1) * progress
        # 横移、转向时抑制轮子差速，用相位奖励驱动交替抬腿。
        stepping = cmd[:, 1:].abs().amax(1) >= .05
        turn_cost = wheel_speed.square().mean(1).clamp_max(1.)
        upright = (-data.projected_gravity_b[:, 2]).clamp(0., 1.)
        return torch.where(stepping, -turn_cost, reward * upright)
