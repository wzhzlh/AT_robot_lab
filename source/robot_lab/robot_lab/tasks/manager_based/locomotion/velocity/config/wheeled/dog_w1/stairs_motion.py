"""DogW1 上阶课程。地形射线仅用于训练奖励。"""
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import RayCaster

from robot_lab.terrain_raycast import raycast_mesh
from robot_lab.gait import stair_traversal_success
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import StairsVelocityCommand


def wheel_stairs_levels(env, env_ids):
    """仅在楼梯回合计数，连续成功三次升级，连续未达标两次降级。"""
    terrain = env.scene.terrain
    term = env.command_manager.get_term("base_velocity")
    valid = term._had_translation[env_ids] & term._start_valid[env_ids]
    failed = env.termination_manager.terminated[env_ids]
    progress = term.metrics["stair_progress"][env_ids]
    success = stair_traversal_success(
        progress, term.metrics["stair_height_change"][env_ids], valid, failed,
        term.cfg.success_distance, term.cfg.min_height_change,
    )
    success &= term.on_top[env_ids]
    previous = term.streak[env_ids]
    streak = torch.where(success, previous.clamp_min(0) + 1, previous.clamp_max(0) - 1)
    up = valid & (streak >= 3) & (terrain.terrain_levels[env_ids] < terrain.max_terrain_level - 1)
    down = valid & (failed | (progress < .6) | (streak <= -2))
    terrain.update_env_origins(env_ids, up, down)
    term.streak[env_ids] = torch.where(valid & ~up & ~down, streak.clamp_max(3), 0)
    stairs = env.scene.env_origins[:, 2].abs() >= 1e-4
    return (terrain.terrain_levels * stairs).sum() / stairs.sum().clamp_min(1)


class WheelStairsCommand(StairsVelocityCommand):
    def __init__(self, cfg, env):
        ranges = cfg.ranges
        self._zero_command_mode = all(
            abs(bound) < 1e-9
            for pair in (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)
            for bound in pair
        )
        super().__init__(cfg, env)
        self.streak = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        names = [leg + "_foot" for leg in ("FR", "FL", "RR", "RL")]
        self.wheel_ids, _ = self.robot.find_bodies(names, preserve_order=True)
        self.on_top = torch.zeros_like(self._start_valid)
        self.flat_error = torch.zeros_like(self.vel_command_b)
        self.flat_steps = torch.zeros_like(self._start_height)

    def _update_command(self):
        super()._update_command()
        # 外沿平台从 x=3 m 开始，给后轮留出上阶空间，再停车避免驶入相邻地块。
        wheel_x = self.robot.data.body_pos_w[:, self.wheel_ids, 0] - self._env.scene.env_origins[:, 0:1]
        self.on_top |= ~self._env._stair_flat_mask & (wheel_x.amin(1) >= 3.08)
        self.vel_command_b.masked_fill_(self.on_top[:, None], 0.)

    def _update_metrics(self):
        super()._update_metrics()
        data = self.robot.data
        floor = self._env.scene.sensors["height_scanner_base"].data.ray_hits_w[..., 2].median(1).values
        # 上阶只认可正向爬升，避免把掉落计作高度收益。
        self.metrics["stair_height_change"] = torch.where(
            self._start_valid & torch.isfinite(floor), (floor - self._start_height).clamp_min(0.), 0.)
        measured = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), 1)
        flat = self._env._stair_flat_mask
        self.flat_error += (measured - self.vel_command_b).abs() * flat[:, None]
        self.flat_steps += flat

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        valid = self._had_translation[ids] & self._start_valid[ids]
        count = valid.sum().clamp_min(1)
        distance = (self.metrics["stair_progress"][ids] * valid).sum() / count
        height = (self.metrics["stair_height_change"][ids] * valid).sum() / count
        error = self.flat_error[ids].sum(0) / self.flat_steps[ids].sum().clamp_min(1)
        self.flat_error[ids] = 0.
        self.flat_steps[ids] = 0.
        success = stair_traversal_success(
            self.metrics["stair_progress"][ids], self.metrics["stair_height_change"][ids],
            valid & self.on_top[ids], self._env.termination_manager.terminated[ids],
            self.cfg.success_distance, self.cfg.min_height_change,
        )
        self.on_top[ids] = False
        metrics = super().reset(env_ids)
        for key, value in zip(("flat_vx_mae", "flat_vy_mae", "flat_yaw_mae"), error):
            metrics[key] = value
        metrics["stair_success_count"] = success.sum()
        metrics["stair_success"] = success.sum() / count
        metrics["stairs_only_distance"] = distance
        metrics["stairs_only_climb"] = height
        return metrics

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # 倒金字塔起点低于零面，平地原点为零。直接读取实际地块，兼容随机回放。
        flat = self._env.scene.env_origins[:, 2].abs() < 1e-4
        self._env._stair_flat_mask = flat
        super()._resample_command(ids)
        # 播放 --zero_command 时，楼梯与平地组都保持真正零指令，用于检查站姿。
        if getattr(self, "_zero_command_mode", False):
            self.vel_command_b[ids] = 0.0
            self.is_standing_env[ids] = True
            self._travel_direction[ids] = 0.0
            return
        stairs = ids[~flat[ids]]
        self.vel_command_b[stairs, 0] = self.vel_command_b[stairs, 0].abs()
        self._travel_direction[stairs, 0] = 1.0

        # 平地组每回合独立抽取直行、横移、转向和停车。
        ids = ids[flat[ids]]
        mode = torch.rand(len(ids), device=self.device)
        sign = torch.where(torch.rand_like(mode) < .5, -1., 1.)
        self.vel_command_b[ids, 0] = sign * (.15 + .29 * torch.rand_like(mode)) * (mode < .50)
        self.vel_command_b[ids, 1] = sign * (.2 + .22 * torch.rand_like(mode)) * ((mode >= .50) & (mode < .70))
        self.vel_command_b[ids, 2] = sign * (.35 + .65 * torch.rand_like(mode)) * ((mode >= .70) & (mode < .90))
        self.is_standing_env[ids] = mode >= .90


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
        self.best_x = torch.zeros(env.num_envs, device=env.device)
        self.best_z = torch.zeros_like(self.best_x)
        self.mesh_path = env.scene.sensors["height_scanner_base"].cfg.mesh_prim_paths[0]

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.best_x[ids] = 0.
        self.best_z[ids] = 0.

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
        height = torch.where(torch.isfinite(ground), (feet[..., 2] - ground - .0765).clamp(0., .35), 0.)
        lift = torch.exp(-((height - rise - .025) / .055).square())
        progress = (data.root_lin_vel_b[:, 0] * vx.sign() / vx.abs().clamp_min(.2)).clamp(0., 1.)
        roll = torch.exp(-((wheel_speed - vx[:, None]) / .35).square()) * contact
        leg_motion = data.joint_vel[:, self.legs].reshape(-1, 4, 3).square().mean(2)
        steady = torch.exp(-leg_motion * .4) * contact
        flat_reward = steady.mean(1) + roll.mean(1) * progress
        # 用世界系净推进和支撑面爬升计分，避免原地摆动、轮子空转或重复上下同一级刷分。
        upright = (-data.projected_gravity_b[:, 2]).clamp(0., 1.)
        stairs = ~env._stair_flat_mask
        x = (data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]).clamp(0., 3.65)
        floor = env.scene.sensors["height_scanner_base"].data.ray_hits_w[..., 2].median(1).values
        z = torch.where(torch.isfinite(floor), floor - env.scene.env_origins[:, 2], 0.).clamp(0., 1.6)
        supported = stairs & (contact.sum(1) >= 2) & (upright > .8)
        dx = (x - self.best_x).clamp_min(0.) * supported
        dz = (z - self.best_z).clamp_min(0.) * supported
        self.best_x.add_(dx)
        self.best_z.add_(dz)
        advance = (dx / (env.step_dt * vx.clamp_min(.2))).clamp_max(1.)
        climb = (dz / env.step_dt).clamp_max(10.)
        # 受阻时保留抬轮信号，降低单纯保持姿态和轮速的收益。
        assist = roll.mean(1) * advance
        stalled = obstacle.any(1) & (data.root_lin_vel_w[:, 0] < .08)
        # 仅受阻轮需要抬升，其他轮在支撑面上继续滚动。离开台阶后恢复平地目标。
        needed = torch.where(obstacle, lift, steady).mean(1)
        stair_reward = needed + assist + 1.5 * advance + 2. * climb - .8 * stalled
        parked = env.command_manager.get_term("base_velocity").on_top
        stair_reward = torch.where(parked, steady.mean(1) + roll.mean(1) + 1.5 * supported, stair_reward)
        reward = torch.where(stairs, stair_reward, flat_reward)
        # 横移、转向时抑制轮子差速，用相位奖励驱动交替抬腿。
        stepping = cmd[:, 1:].abs().amax(1) >= .05
        turn_cost = wheel_speed.square().mean(1).clamp_max(1.)
        error = data.joint_pos[:, self.legs] - data.default_joint_pos[:, self.legs]
        # 平均误差拉住整机，最大误差专门惩罚单条腿折叠/外撇的反常姿态。
        posture = error.square().mean(1) + error.square().amax(1)
        # 零指令（含到顶停车）在台阶和平地都恢复标称站姿；台阶攀爬不约束腿姿。
        idle = (vx.abs() < .05) & ~stepping
        # 到顶停车不能靠“腿不动+轮接地”奖励冻结在爬阶姿态，姿态差时衰减停车奖励。
        reward = torch.where(parked, reward * torch.exp(-4.0 * posture), reward)
        posture_weight = torch.where(idle, 6.0, 2.2 * env._stair_flat_mask)
        reward -= posture_weight * posture
        return torch.where(stepping, -turn_cost, reward * upright)
