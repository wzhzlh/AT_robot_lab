"""石块路线的航向控制、终点与难度更新。"""

import torch

from .stones_planner import StonesPlanner, STOP_X, SETTLE_S
from .commands import DogW1VelocityCommand
from .stones_layout import END_X, FLOOR_Z, HEIGHT, PLATFORM_SIZE, ROUTE
from .stones_goal_math import advance_goal_hold, goal_approach_score, goal_valid
from isaaclab.utils.math import quat_from_euler_xyz


class DogW1StonesVelocityCommand(DogW1VelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.route = torch.tensor(ROUTE, device=self.device)
        self.index = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # 固定 35% 平地组，剩余 65% 梅花桩组，避免每次回合重采样导致任务切换。
        flat_count = round(0.35 * self.num_envs)
        self.flat = torch.zeros_like(self.index, dtype=torch.bool)
        self.flat[torch.randperm(self.num_envs, device=self.device)[:flat_count]] = True
        self.finished = torch.zeros_like(self.flat)
        self.reached_this_step = torch.zeros_like(self.flat)
        self.speed = torch.zeros_like(self.vel_command_b[:, 0])
        self.planner = None if getattr(cfg, "joint_teacher", False) else StonesPlanner(self.device)
        if self.planner is None:
            from .stones_layout import STONE_XY
            self.centers = torch.tensor(STONE_XY, device=self.device)
            self.visited = torch.zeros(self.num_envs, len(STONE_XY), dtype=torch.bool, device=self.device)
            self.complete_time = torch.full_like(self.speed, float("inf"))
        self.start_x = torch.zeros_like(self.speed)
        self.physics_ticks = torch.zeros_like(self.index)
        self.last_step = -1
        self.goal_hold_steps = torch.zeros_like(self.speed)
        self.goal_event = torch.zeros_like(self.flat)
        self.goal_last_step = -1
        # UniformVelocityCommand 不保证在 __init__ 时调用 override 的重采样方法。
        # 显式初始化两组命令和出生点，确保首个 episode 使用任务专属速度范围。
        initial_env_ids = torch.arange(self.num_envs, device=self.device)
        self._resample_command(initial_env_ids)

    def reset(self, env_ids=None):
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()
        )
        extras = super().reset(ids)
        # 重置时重新应用分组，避免桩组沿用通用速度指令。
        self._resample_command(ids)
        return extras

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self._place_on_task_surface(env_ids)
        self.physics_ticks[env_ids] = 0
        for name in ("_dog_w1_base_contact_termination", "_dog_w1_base_contact_penalty",
                     "_dog_w1_stone_progress", "_dog_w1_stall_state", "_dog_w1_support_loss",
                     "_dog_w1_floor_contact"):
            state = getattr(self._env, name, None)
            if state is not None:
                if "failed" in state or "emitted" in state:
                    state["elapsed"][env_ids] = 0.0
                    state["failed" if "failed" in state else "emitted"][env_ids] = False
                    continue
                x = self.robot.data.root_pos_w[env_ids, 0] - self._env.scene.env_origins[env_ids, 0]
                if "best" in state:
                    state["best"][env_ids] = x
                elif "start_x" in state:
                    state["start_x"][env_ids] = x
                    state["elapsed"][env_ids] = 0
                elif "elapsed" in state:
                    state["elapsed"][env_ids] = 0
        if self.planner is None:
            self.visited[env_ids] = False
            self.complete_time[env_ids] = float("inf")
        plan = getattr(self._env, "_dog_w1_stone_foot_plan", None)
        if plan is not None:
            plan["fresh"][env_ids] = True
            plan["index"][env_ids] = 0
            plan["visited_stones"][env_ids] = False
            plan["stone_complete_time"][env_ids] = float("inf")
            plan["landed"][env_ids] = False
        self.index[env_ids] = 0
        self.finished[env_ids] = False
        self.reached_this_step[env_ids] = False
        self.goal_hold_steps[env_ids] = 0.0
        self.goal_event[env_ids] = False
        flat_ids = env_ids[self.flat[env_ids]]
        stone_ids = env_ids[~self.flat[env_ids]]
        if len(flat_ids):
            # 使用梅花桩改写 x 范围前保存的正常平地 x/y/yaw 指令范围。
            for index, name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
                low, high = self.cfg.flat_velocity_ranges[name]
                self.vel_command_b[flat_ids, index] = torch.empty(
                    len(flat_ids), device=self.device
                ).uniform_(low, high)
            self.speed[flat_ids] = 0.0
        if len(stone_ids):
            # 轮速与摆动轨迹使用同一巡航速度。
            low, high = getattr(self.cfg, "stone_velocity_range", self.cfg.ranges.lin_vel_x)
            speed = torch.empty_like(self.speed[stone_ids]).uniform_(low, high)
            self.speed[stone_ids] = speed
            self.vel_command_b[stone_ids, 0] = speed
            self.vel_command_b[stone_ids, 1:] = 0.0

    def _place_on_task_surface(self, env_ids):
        """重置后把两组机器人分别放到起点平台或无障碍地面。"""
        robot = self.robot
        pose = robot.data.root_pose_w[env_ids].clone()
        origins = self._env.scene.env_origins[env_ids]
        flat = self.flat[env_ids]
        # 四轮全部重置在起点平台内，让策略从对称四轮支撑开始迈出第一步。
        # 起点在平台前半段，保留轮端滚动助推身体前移的空间，同时让首个前轮接近 S1。
        stone_x = torch.empty(len(env_ids), device=self.device).uniform_(0.27, 0.32)
        self.start_x[env_ids] = stone_x
        stone_y = torch.empty(len(env_ids), device=self.device).uniform_(-0.03, 0.03)
        stone_xy = torch.stack((stone_x, stone_y), dim=1)
        # 平地出生点位于环境单元内，处于桩间地面盒体 x 边界之外。
        flat_x = torch.full((len(env_ids),), -3.35, device=self.device)
        flat_y = torch.empty(len(env_ids), device=self.device).uniform_(-1.0, 1.0)
        pose[:, 0] = origins[:, 0] + torch.where(flat, flat_x, stone_xy[:, 0])
        pose[:, 1] = origins[:, 1] + torch.where(flat, flat_y, stone_xy[:, 1])
        # 默认轮底相对 base 约 0.307 m，留少量接触预压，避免首个策略动作在悬空时抬腿。
        stone_base_z = FLOOR_Z + HEIGHT + 0.3065
        pose[:, 2] = origins[:, 2] + torch.where(flat, 0.35, stone_base_z)
        yaw = torch.atan2(2 * (pose[:, 3] * pose[:, 6] + pose[:, 4] * pose[:, 5]),
                          1 - 2 * (pose[:, 5].square() + pose[:, 6].square()))
        yaw = torch.where(flat, yaw, torch.zeros_like(yaw))
        zero = torch.zeros_like(yaw)
        pose[:, 3:7] = quat_from_euler_xyz(zero, zero, yaw)
        robot.write_root_pose_to_sim(pose, env_ids=env_ids)
        robot.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)

    def target_delta(self):
        xy = self.robot.data.root_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        return self.route[self.index] - xy

    def update_progress(self):
        step = self._env.common_step_counter
        if self.last_step != step:
            arrived = (~self.flat) & (self.target_delta().norm(dim=1) < 0.22)
            self.reached_this_step.copy_(arrived & ~self.finished)
            at_end = self.index == len(ROUTE) - 1
            self.index += (arrived & ~at_end).long()
            self.last_step = step

    def _update_command(self):
        flat = self.flat
        if flat.any():
            # 平地组使用原有 DogW1 x/y/yaw 速度命令更新规则。
            from isaaclab.envs.mdp.commands import UniformVelocityCommand
            UniformVelocityCommand._update_command(self)
        if (~flat).any():
            self.update_progress()
        # 梅花桩组始终正对 +x，不采样横移或偏航指令。
        self.vel_command_b[:, 2] = torch.where(flat, self.vel_command_b[:, 2],
                                                torch.zeros_like(self.vel_command_b[:, 2]))
        # 前轮登台时后轮仍在桩上，等最后一轮跨过间隙再停车。
        stone_speed = self.speed if self.planner is None else torch.where(self.finished | (self.reference_x() >= STOP_X), 0.0, self.speed)
        self.vel_command_b[:, 0] = torch.where(flat, self.vel_command_b[:, 0], stone_speed)
        self.vel_command_b[:, 1] = torch.where(flat, self.vel_command_b[:, 1], torch.zeros_like(stone_speed))

    def reference_x(self):
        # PPO 会随机初始化 episode_length_buf，摆动相位必须使用独立物理时钟。
        elapsed = (self.physics_ticks * self._env.physics_dt - SETTLE_S).clamp_min(0.)
        return self.start_x + elapsed * self.speed


def _wheel_contact_state(env):
    wheel_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    sensor = env.scene.sensors["contact_forces"]
    sensor_ids, _ = sensor.find_bodies(wheel_names, preserve_order=True)
    return sensor.data.current_contact_time[:, sensor_ids] > 0.0


def stones_goal_reached(env):
    cmd = env.command_manager.get_term("base_velocity")
    step = env.common_step_counter
    if cmd.goal_last_step != step:
        data = cmd.robot.data
        env_xy = data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
        wheel_ids, _ = cmd.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
        wheel_xy = data.body_pos_w[:, wheel_ids, :2] - env.scene.env_origins[:, None, :2]
        contacts = _wheel_contact_state(env)
        valid = goal_valid(
            env_xy, wheel_xy, contacts, data.root_lin_vel_w, data.root_ang_vel_w,
            data.projected_gravity_b[:, 2], END_X, PLATFORM_SIZE,
        )
        valid &= ~cmd.flat
        # 仅到达平台不算完成，必须已在六个独立桩顶采到真实接触。
        if cmd.planner is None:
            # 仅用物理接触评分，不生成参考轨迹或目标轮序。
            from .stones_layout import STONE_SIZE
            z = data.body_pos_w[:, wheel_ids, 2] - env.scene.env_origins[:, 2:3]
            on_top = contacts & ((z - FLOOR_Z - HEIGHT - .0765).abs() < .025)
            distance = (wheel_xy[:, :, None] - cmd.centers).abs().amax(-1)
            cmd.visited |= ((distance <= STONE_SIZE / 2) & on_top[:, :, None]).any(1)
            valid &= cmd.visited.all(1)
            cmd.complete_time = torch.where(cmd.visited.all(1) & cmd.complete_time.isinf(),
                                            cmd.physics_ticks * env.physics_dt, cmd.complete_time)
        else:
            valid &= env._dog_w1_stone_foot_plan["visited_stones"].all(dim=1)
        cmd.goal_hold_steps, cmd.goal_event, cmd.finished = advance_goal_hold(
            valid, cmd.goal_hold_steps, cmd.finished, env.step_dt,
        )
        cmd.goal_last_step = step
    return cmd.finished


def goal_hold_reward(env):
    """终点附近按机身位置、落轮覆盖、接触和姿态稳定性提供渐进引导。"""
    cmd = env.command_manager.get_term("base_velocity")
    data = cmd.robot.data
    env_xy = data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    wheel_ids, _ = cmd.robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)
    wheel_xy = data.body_pos_w[:, wheel_ids, :2] - env.scene.env_origins[:, None, :2]
    contacts = _wheel_contact_state(env)
    score = goal_approach_score(
        env_xy, wheel_xy, contacts, data.projected_gravity_b,
        data.root_lin_vel_w, data.root_ang_vel_w, END_X, PLATFORM_SIZE,
    )
    return score * ~cmd.flat


def stone_success_reward(env):
    stones_goal_reached(env)
    return env.command_manager.get_term("base_velocity").goal_event.float() / env.step_dt


def stones_terrain_levels(env, env_ids):
    terrain = env.scene.terrain
    cmd = env.command_manager.get_term("base_velocity")
    # 用沿路线的净位移，避免在原地来回摆动触发升级。
    progress = cmd.robot.data.root_pos_w[env_ids, 0] - terrain.env_origins[env_ids, 0]
    expected = (cmd.speed[env_ids] * env.cfg.episode_length_s).clamp_max(ROUTE[-1][0])
    active = (cmd.speed[env_ids] > 0) & ~cmd.flat[env_ids]
    success = cmd.finished[env_ids]
    failed = env.termination_manager.terminated[env_ids]
    up = active & ~failed & (success | (progress > 0.8 * expected))
    down = active & ~success & (progress < 0.4 * expected)
    terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()
