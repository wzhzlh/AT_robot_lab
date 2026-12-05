"""Fixed-wall traversal objectives in environment-local world coordinates."""

import torch
from isaaclab.managers import ManagerTermBase


def _col(value):
    """Return a column view for per-env scalars, leaving plain scalars untouched."""
    return value[:, None] if getattr(value, "ndim", 0) > 0 else value


def wall_geometry(env):
    """Return (wall center x, wall top height) in env-local frame, or None without a wall in scene."""
    if "WallFront" not in env.scene.keys():
        return None
    pos = env.scene["WallFront"].data.root_pos_w - env.scene.env_origins
    return pos[:, 0], pos[:, 2] + env.cfg.wall_height / 2


def wheel_contact_forces(env, sensor_cfg):
    """按配置的轮序返回世界坐标系三轴合力，单位 N。"""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w
    return forces[:, sensor_cfg.body_ids].flatten(start_dim=1)


def crossing_conditions(base, feet, gravity_z, angular_speed, wall_x, thickness, half_length, margin,
                        foot_margin, lane_margin, upright_threshold, max_angular_speed,
                        min_base_height, max_base_height, max_foot_height):
    """Require rear chassis clearance, every wheel behind wall, and upright landing."""
    far_face = _col(wall_x + thickness / 2)
    far_1d = far_face[:, 0] if getattr(far_face, "ndim", 0) > 0 else far_face
    crossed = (base[:, 0] > far_1d + margin) & (feet[..., 0] > far_face + foot_margin).all(dim=1)
    in_lane = (base[:, 1].abs() < half_length - lane_margin) & (feet[..., 1].abs() < half_length).all(dim=1)
    stable = (gravity_z < -upright_threshold) & (angular_speed < max_angular_speed) & (base[:, 2] > min_base_height) & (base[:, 2] < max_base_height)
    landed = (feet[..., 2] < max_foot_height).all(dim=1)
    return crossed & in_lane & stable & landed


class WallTraversalReward(ManagerTermBase):
    """Monotonic progress plus one success bonus; no reward for oscillating at wall."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.params = cfg.params
        self.last_step = -1
        self.best_x = torch.zeros(env.num_envs, device=env.device)
        self.stable_time = torch.zeros_like(self.best_x)
        self.landed = torch.zeros_like(self.best_x, dtype=torch.bool)
        self.cleared = torch.zeros_like(self.best_x, dtype=torch.bool)
        self.timer_breaks = torch.zeros(env.num_envs, 3, device=env.device)
        self.best_stability = torch.zeros_like(self.best_x)
        self.stability_gain = torch.zeros_like(self.best_x)
        self.best_departure = torch.zeros_like(self.best_x)
        self.departure_gain = torch.zeros_like(self.best_x)
        self.landing_x = torch.zeros_like(self.best_x)
        self.success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.bonus = torch.zeros_like(self.best_x)
        self.progress = torch.zeros_like(self.best_x)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # HIM 按样本数汇总；每个符合分母条件的结束回合仅贡献一个布尔值。
        cleared = self.cleared[ids]
        landed = self.landed[ids]
        if cleared.any():
            counts = self.timer_breaks[ids][cleared]
            for i, cause in enumerate(("wheel_height", "base_height", "angular_speed")):
                self._env.extras["log"][f"Metrics/wall/timer_breaks_{cause}"] = counts[:, i].clone()
            self._env.extras["log"]["Metrics/wall/stable_given_cleared"] = landed[cleared].float()
        if landed.any():
            self._env.extras["log"]["Metrics/wall/departed_given_stable"] = self.success[ids][landed].float()
        for value in (self.best_stability, self.stability_gain, self.best_departure, self.departure_gain):
            value[ids] = 0.
        self.timer_breaks[ids] = 0.
        self.best_x[ids] = 0.
        self.stable_time[ids] = 0.
        self.landed[ids] = False
        self.cleared[ids] = False
        self.landing_x[ids] = 0.
        self.success[ids] = False
        self.bonus[ids] = 0.
        self.progress[ids] = 0.
        # Keep last_step: other environments must not advance twice on partial reset.

    def evaluate(self, env):
        if self.last_step == env.common_step_counter:
            return
        self.last_step = env.common_step_counter
        p = self.params
        response = env.reward_manager.get_term_cfg("wall_response_hip").func
        response.evaluate(env)
        response_params = getattr(response, "params", None)
        if response_params is not None:
            p["wall_x"] = response_params["wall_x"]
            p["wall_height"] = response_params["wall_height"]
        data = env.scene["robot"].data
        base = data.root_pos_w - env.scene.env_origins
        feet = data.body_pos_w[:, p["asset_cfg"].body_ids] - env.scene.env_origins[:, None, :]
        lane = base[:, 1].abs() < p["wall_length"] / 2 - p["lane_margin"]
        x = base[:, 0].clamp_min(0.).clamp(max=p["wall_x"] + p["progress_limit"])
        wall = env.command_manager.get_term("base_velocity").wall_episode
        self.progress = (x - self.best_x).clamp_min(0.) * lane * wall
        self.best_x = torch.maximum(self.best_x, x)
        angular_speed = torch.linalg.vector_norm(data.root_ang_vel_b, dim=1)
        candidate = crossing_conditions(
            base, feet, data.projected_gravity_b[:, 2],
            angular_speed,
            p["wall_x"], p["wall_thickness"], p["wall_length"] / 2, p["base_margin"],
            p["foot_margin"], p["lane_margin"], p["upright_threshold"], p["max_angular_speed"],
            p["min_base_height"], p["max_base_height"], p["max_foot_height"],
        )
        candidate &= torch.linalg.vector_norm(data.root_lin_vel_b, dim=1) < p["max_linear_speed"]
        response = env.reward_manager.get_term_cfg("wall_response_hip").func
        response.evaluate(env)
        cleared = wall & (response.climb_step == 4) & response.all_ground
        self.cleared |= cleared
        ready = cleared & candidate
        interrupted = (self.stable_time > 0.) & ~ready & ~self.landed
        self.timer_breaks[:, 0] += interrupted & (feet[..., 2].amax(dim=1) >= p["max_foot_height"])
        self.timer_breaks[:, 1] += interrupted & ((base[:, 2] <= p["min_base_height"]) | (base[:, 2] >= p["max_base_height"]))
        self.timer_breaks[:, 2] += interrupted & (angular_speed >= p["max_angular_speed"])
        self.stable_time = torch.where(ready, self.stable_time + env.step_dt, 0.)
        stability = (self.stable_time / p["stable_duration"]).clamp(0., 1.)
        self.stability_gain = (stability - self.best_stability).clamp_min(0.)
        self.best_stability = torch.maximum(self.best_stability, stability)
        stable = ready & (self.stable_time >= p["stable_duration"])
        self.landing_x = torch.where(stable & ~self.landed, base[:, 0], self.landing_x)
        self.landed |= stable
        distance = (base[:, 0] - self.landing_x) / p["departure_distance"]
        departure = distance.clamp(0., 1.) * self.landed * candidate
        self.departure_gain = (departure - self.best_departure).clamp_min(0.)
        self.best_departure = torch.maximum(self.best_departure, departure)
        success = (self.landed & candidate & (data.root_lin_vel_b[:, 0] > .05)
                   & (base[:, 0] >= self.landing_x + p["departure_distance"]))
        if "overspeed_margin" in p:
            success &= ~wall_overspeed(env, "base_velocity", p["overspeed_margin"])
        self.bonus = (success & ~self.success).float()
        self.success |= success

    def __call__(self, env, asset_cfg, wall_x, wall_thickness, wall_length,
                 progress_scale, success_bonus, departure_distance, progress_limit, base_margin, foot_margin,
                 lane_margin, upright_threshold, max_angular_speed, max_linear_speed,
                 min_base_height, max_base_height, max_foot_height, stable_duration, wall_height=None, overspeed_margin=None):
        self.evaluate(env)
        # Isaac Lab multiplies reward terms by dt; preserve discrete progress/bonus.
        return (progress_scale * self.progress + success_bonus * self.bonus) / env.step_dt


def wall_success(env):
    term = env.reward_manager.get_term_cfg("wall_task").func
    term.evaluate(env)
    return term.success


def wall_stop_after_clear(env):
    term = env.reward_manager.get_term_cfg("wall_task").func
    term.evaluate(env)
    return term.stability_gain / env.step_dt


def wall_departure_progress(env):
    term = env.reward_manager.get_term_cfg("wall_task").func
    term.evaluate(env)
    return term.departure_gain / env.step_dt


def wall_landing_recovery(env):
    term = env.reward_manager.get_term_cfg("wall_task").func
    term.evaluate(env)
    # 首次清墙至稳定期间，每一步都反馈超限程度，避免必须先稳定才有学习信号。
    data = env.scene["robot"].data
    speed_ratio = torch.linalg.vector_norm(data.root_ang_vel_b, dim=1) / term.params["max_angular_speed"]
    return term.cleared * ~term.landed * (speed_ratio - 1.).clamp(0., 3.)


class WallOutOfLane(ManagerTermBase):
    """保留原越界终止项，按触发方向记录本批已结束回合。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.exits = torch.zeros(env.num_envs, 3, device=env.device, dtype=torch.bool)

    def __call__(self, env, half_width, min_x, max_x):
        geom = wall_geometry(env)
        if geom is not None:
            cfg = env.cfg
            max_x = geom[0] + cfg.wall_thickness / 2 + cfg.wall_base_margin + 1.0
        base = env.scene["robot"].data.root_pos_w - env.scene.env_origins
        self.exits[:, 0] = base[:, 0] > max_x
        self.exits[:, 1] = base[:, 0] < min_x
        self.exits[:, 2] = base[:, 1].abs() > half_width
        self.exits &= env.command_manager.get_term("base_velocity").wall_episode[:, None]
        return self.exits.any(dim=1)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        finished = self._env.episode_length_buf[ids] > 0
        if finished.any():
            rates = self.exits[ids][finished].float().mean(dim=0)
            for direction, rate in zip(("forward", "backward", "lateral"), rates):
                self._env.extras["log"][f"Metrics/wall/exit_{direction}_rate"] = rate
        self.exits[ids] = False


def wall_clearance_error(env, asset_cfg, wall_x, wall_thickness, wall_height, foot_radius, near_margin, clearance_margin,
                         hold=None):
    """Only wheels near the wall need to clear its top; no unbounded height reward.

    ``hold`` 可选，逐轮 0/1 掩码：抬轮进行中为 0，可避免"抬到一半一直被罚"。
    """
    geom = wall_geometry(env)
    if geom is not None:
        wall_x, wall_height = geom
    wall_x, wall_height = _col(wall_x), _col(wall_height)
    data = env.scene["robot"].data
    feet = data.body_pos_w[:, asset_cfg.body_ids] - env.scene.env_origins[:, None, :]
    near = (feet[..., 0] - wall_x).abs() < wall_thickness / 2 + near_margin
    deficit = (wall_height + foot_radius + clearance_margin - feet[..., 2]).clamp_min(0.)
    state = env.reward_manager.get_term_cfg("wall_response_hip").func
    state.evaluate(env)
    mask = near * state.values["swing_eligible"]
    if hold is not None:
        mask = mask * hold
    return (deficit.square() * mask).mean(dim=1)


class WallFootClearance(ManagerTermBase):
    """净空亏空惩罚，但对正在上升的轮子免罚（只惩罚贴着墙不动/往下压）。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev_z = None
        self.valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.valid[ids] = False

    def __call__(self, env, asset_cfg, wall_x, wall_thickness, wall_height, foot_radius, near_margin,
                 clearance_margin, rise_speed):
        feet_z = env.scene["robot"].data.body_pos_w[:, asset_cfg.body_ids, 2]
        if self.prev_z is None:
            self.prev_z = feet_z.clone()
            self.valid[:] = True
        fresh = ~self.valid
        if fresh.any():
            self.prev_z = torch.where(fresh[:, None], feet_z, self.prev_z)
            self.valid[:] = True
        rising = (feet_z - self.prev_z) / env.step_dt > rise_speed
        rising = rising | fresh[:, None]
        self.prev_z = feet_z.clone()
        hold = (~rising).float()
        return wall_clearance_error(env, asset_cfg, wall_x, wall_thickness, wall_height, foot_radius,
                                    near_margin, clearance_margin, hold=hold)


def wall_base_clearance(env, wall_x, wall_height, overlap_half_width, clearance_margin):
    geom = wall_geometry(env)
    if geom is not None:
        wall_x, wall_height = geom
    base = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    overlap = (base[:, 0] - wall_x).abs() < overlap_half_width
    return (wall_height + clearance_margin - base[:, 2]).clamp_min(0.).square() * overlap * env.command_manager.get_term("base_velocity").wall_episode


def wall_base_height(env, target_height, near_half_width, near_scale):
    """机身高度跟踪；贴墙/骑跨阶段按 near_scale 降权，否则会压住抬腿所需的高度。"""
    base = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    wall = env.command_manager.get_term("base_velocity").wall_episode
    geom = wall_geometry(env)
    if geom is None:
        near = torch.zeros_like(wall)
    else:
        near = wall & ((base[:, 0] - geom[0]).abs() < near_half_width)
    scale = torch.where(near, torch.full_like(base[:, 2], near_scale), torch.ones_like(base[:, 2]))
    return scale * (base[:, 2] - target_height).square()


def wall_feet_distance_y(env, stance_width, std, asset_cfg):
    """站距指数奖励；墙回合的响应/骑跨阶段关掉，避免奖励外撇挡路。"""
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rewards import feet_distance_y_exp

    state = env.reward_manager.get_term_cfg("wall_response_hip").func
    state.evaluate(env)
    climbing = env.command_manager.get_term("base_velocity").wall_episode
    climbing = climbing & ((state.stage == 1) | (state.stage == 2))
    return feet_distance_y_exp(env, stance_width, std, asset_cfg) * (~climbing).float()


def wall_velocity_tracking(env, command_name, std):
    command = env.command_manager.get_term(command_name)
    target = command.command[:, 0]
    data = env.scene["robot"].data
    vx = data.root_lin_vel_b[:, 0]
    # 高速样本使用相对误差带，低速跨墙保留原有容差。
    tolerance = (0.4 * target).clamp_min(std)
    tracking = torch.exp(-((vx - target) / tolerance).square())
    # 前行命令要求实际速度达到目标比例；清墙后目标归零时，改为奖励速度接近 0（停机）。
    forward_gate = (vx / target.clamp_min(1e-6)).clamp(0., 1.)
    stop_gate = torch.exp(-(vx / std).square())
    moving = torch.where(target > 1e-6, forward_gate, stop_gate)
    upright = (-data.projected_gravity_b[:, 2] / 0.7).clamp(0., 1.)
    wall_score = tracking * moving * (1. - 0.3 * command.climb_fraction)
    xy_error = data.root_lin_vel_b[:, :2] - command.command[:, :2]
    flat_score = torch.exp(-xy_error.square().sum(dim=1) / std**2)
    return torch.where(command.wall_episode, wall_score, flat_score) * upright


def wall_forward_speed_excess(env, command_name, margin):
    """墙回合中超过当前前进指令容差的速度，单位 m/s。"""
    command = env.command_manager.get_term(command_name)
    vx = env.scene["robot"].data.root_lin_vel_b[:, 0]
    return (vx - command.command[:, 0] - margin).clamp_min(0.) * command.wall_episode


def wall_overspeed(env, command_name, margin):
    return wall_forward_speed_excess(env, command_name, margin) > 0.


def wall_failure(env):
    manager = env.termination_manager
    failed = (manager.get_term("wall_response_failed") | manager.get_term("wall_out_of_lane")
              | manager.get_term("bad_orientation") | manager.get_term("wall_overspeed"))
    return failed.float() / env.step_dt


def wheel_fore_aft_posture(env, feet, nominal_x, roll_tolerance, climb_tolerance, error_scale):
    """直滚时轮心应靠近标称纵向位置，越墙时给正在抬升的轮子更多行程。"""
    from isaaclab.utils.math import quat_apply_inverse

    term = env.command_manager.get_term("base_velocity")
    state = env.reward_manager.get_term_cfg("wall_response_hip").func
    state.evaluate(env)
    data = env.scene[feet.name].data
    offsets = data.body_link_pos_w[:, feet.body_ids] - data.root_link_pos_w[:, None, :]
    rotation = data.root_link_quat_w[:, None, :].expand(-1, offsets.shape[1], -1)
    x = quat_apply_inverse(rotation, offsets)[..., 0]
    tolerance = torch.where(state.values["swing_eligible"], climb_tolerance, roll_tolerance)
    excess = ((x - x.new_tensor(nominal_x)).abs() - tolerance).clamp_min(0.)
    straight = (term.command[:, 1:] == 0.).all(dim=1)
    return (term.wall_episode | straight) * (excess / error_scale).square().amax(dim=1)


def wall_rolling_posture(env, legs, feet, min_hind_half_width):
    """平地时约束折腿、倾斜和后轮内收；跨墙阶段允许姿态调整。"""
    from isaaclab.utils.math import quat_apply_inverse

    state = env.reward_manager.get_term_cfg("wall_response_hip").func
    state.evaluate(env)
    flat = ((state.stage == 0) | (state.stage == 3)) & env.command_manager.get_term("base_velocity").wall_episode
    data = env.scene[legs.name].data
    leg_error = data.joint_pos[:, legs.joint_ids] - data.default_joint_pos[:, legs.joint_ids]
    offsets = data.body_link_pos_w[:, feet.body_ids] - data.root_link_pos_w[:, None, :]
    orientation = data.root_link_quat_w[:, None, :].expand(-1, 2, -1)
    lateral = quat_apply_inverse(orientation, offsets)[..., 1]
    outward = torch.stack((lateral[:, 0], -lateral[:, 1]), dim=1)
    inward = (1. - outward / min_hind_half_width).clamp_min(0.)
    tilt = data.projected_gravity_b[:, :2].square().sum(dim=1)
    return flat * (leg_error.square().mean(dim=1) + tilt + inward.square().sum(dim=1))


class WallHindAlignment(ManagerTermBase):
    """前轮到达墙后沿后，限制后膝和后轮向机身中线内收。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.reversed_order = torch.zeros_like(self.active)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        eligible = self.active[ids]
        if eligible.any():
            self._env.extras["log"]["Metrics/wall/hind_order_reversal_given_straddle"] = (
                self.reversed_order[ids][eligible].float().mean()
            )
        self.active[ids] = False
        self.reversed_order[ids] = False

    def __call__(self, env, hind, knee_margin, wheel_margin):
        from isaaclab.utils.math import quat_apply_inverse

        state = env.reward_manager.get_term_cfg("wall_response_hip").func
        state.evaluate(env)
        p = state.params
        far = _col(p["wall_x"] + p["wall_thickness"] / 2)
        data = env.scene[hind.name].data
        in_lane = (data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]).abs() < p["lane_half_width"]
        # previous_feet_x 在 evaluate 内已写入当前轮位。几何门控也覆盖无碰撞跨越。
        self.active |= env.command_manager.get_term("base_velocity").wall_episode & in_lane & (state.previous_feet_x[:, :2] >= far).any(dim=1)
        offsets = data.body_link_pos_w[:, hind.body_ids] - data.root_link_pos_w[:, None, :]
        quat = data.root_link_quat_w[:, None, :].expand(-1, 4, -1)
        lateral = quat_apply_inverse(quat, offsets)[..., 1]
        left, right = lateral[:, ::2], lateral[:, 1::2]
        self.reversed_order |= self.active & (left <= right).any(dim=1)
        margins = lateral.new_tensor([knee_margin, wheel_margin])
        # 取最严重的内收部位，避免单腿交叉被其他三个正常部位稀释。
        deficit = (1.0 - torch.minimum(left, -right) / margins).clamp(0., 2.)
        return self.active * deficit.amax(dim=1).square()
