"""Filtered-contact-triggered wall response; tunable values live in wall_env_cfg."""

import torch
from isaaclab.managers import ManagerTermBase


def response_transition(stage, elapsed, force, crossed, cleared, triggered, dt, threshold, timeout):
    """Stages 0 approach, 1 front response, 2 hind response, 3 recovery; 4 failure."""
    entering = (stage == 0) & ~triggered & (force > threshold)
    stage = torch.where(entering, 1, stage)
    triggered = triggered | entering
    active = (stage == 1) | (stage == 2)
    elapsed = torch.where(active, elapsed + dt, elapsed)
    # 两前轮越过远侧边缘后才切换后轮响应。
    stage = torch.where((stage == 1) & crossed[:, :2].all(dim=1), 2, stage)
    stage = torch.where(((stage == 1) | (stage == 2)) & cleared, 3, stage)
    stage = torch.where(((stage == 1) | (stage == 2)) & (elapsed >= timeout), 4, stage)
    return stage, elapsed, triggered


def filtered_force(sensor):
    matrix = sensor.data.force_matrix_w
    if matrix is None:
        raise RuntimeError("Wall response requires contact sensors filtered to Wall, not net ground forces.")
    return matrix.sum(dim=(1, 2))


def wall_geometry(env):
    """Return (wall center x, wall top height) in env-local frame, or None without a wall in scene."""
    if "WallFront" not in env.scene.keys():
        return None
    pos = env.scene["WallFront"].data.root_pos_w - env.scene.env_origins
    return pos[:, 0], pos[:, 2] + env.cfg.wall_height / 2


def contact_tangent_velocity(com_velocity, angular_velocity, center, com, normal, radius):
    offset = center - com - radius * normal
    velocity = com_velocity + torch.cross(angular_velocity, offset, dim=-1)
    return velocity - (velocity * normal).sum(dim=-1, keepdim=True) * normal


class WallContactState(ManagerTermBase):
    """Own state once per control step; expose separate named reward components."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.params = cfg.params
        self.stage = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.climb_step = torch.zeros_like(self.stage)
        self.all_ground = torch.zeros_like(self.stage, dtype=torch.bool)
        self.front_top_seen = torch.zeros(env.num_envs, 2, device=env.device, dtype=torch.bool)
        self.elapsed = torch.zeros(env.num_envs, device=env.device)
        self.triggered = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.crossed = torch.zeros(env.num_envs, 4, dtype=torch.bool, device=env.device)
        self.touch_step = torch.zeros_like(self.crossed, dtype=torch.long)
        self.best_base = torch.zeros(env.num_envs, device=env.device)
        self.best_feet = torch.zeros(env.num_envs, 4, device=env.device)
        self.best_lift = torch.zeros_like(self.best_feet)
        self.previous_feet_x = torch.zeros_like(self.best_feet)
        self.progress_anchor = torch.zeros_like(self.best_base)
        self.stall_time = torch.zeros_like(self.best_base)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.base_contact_time = torch.zeros(env.num_envs, device=env.device)
        self.last_step = -1
        self.values = {}

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        valid = self.initialized[ids] & self._env.command_manager.get_term("base_velocity").wall_episode[ids]
        if valid.any():
            # 在清空已结束环境的状态前，按本批回合计算通过率和互斥失败率。
            crossed = self.crossed[ids][valid]
            failed = self.stage[ids][valid] == 4
            timed_out = failed & (self.elapsed[ids][valid] >= self.params["response_timeout"])
            self._env.extras["log"].update({
                "Metrics/wall/front_pair_clear_rate": crossed[:, :2].all(dim=1).float().mean(),
                "Metrics/wall/hind_pair_clear_rate": crossed[:, 2:].all(dim=1).float().mean(),
                "Metrics/wall/response_timeout_rate": timed_out.float().mean(),
                "Metrics/wall/base_push_failure_rate": (failed & ~timed_out).float().mean(),
            })
        for tensor in (self.stage, self.climb_step, self.all_ground, self.front_top_seen, self.elapsed, self.triggered, self.crossed, self.touch_step, self.best_base,
                       self.best_feet, self.best_lift, self.previous_feet_x, self.progress_anchor, self.stall_time, self.initialized, self.base_contact_time):
            tensor[ids] = 0
        for value in self.values.values():
            value[ids] = 0

    def evaluate(self, env):
        if self.last_step == env.common_step_counter:
            return
        self.last_step = env.common_step_counter
        p = self.params
        geom = wall_geometry(env)
        if geom is not None:
            p["wall_x"], p["wall_height"] = geom
        wall_x = p["wall_x"][:, None] if geom is not None else p["wall_x"]
        wall_h = p["wall_height"][:, None] if geom is not None else p["wall_height"]
        robot = env.scene["robot"]
        data = robot.data
        feet_ids = p["feet_cfg"].body_ids
        base = data.root_pos_w - env.scene.env_origins
        feet = data.body_pos_w[:, feet_ids] - env.scene.env_origins[:, None, :]
        # 抬轮只按“腿把轮子相对机身抬起来”计分：机身整体仰起/升高不刷分。
        tilt = torch.linalg.vector_norm(data.projected_gravity_b[:, :2], dim=-1)
        upright_gate = torch.exp(-.5 * (tilt / p.get("lift_upright_sigma", 0.35)).square())
        lift_height = feet[..., 2] - (base[:, 2] - p.get("nominal_base_height", 0.365))[:, None]
        self.best_base = torch.where(self.initialized, self.best_base, base[:, 0])
        self.best_feet = torch.where(self.initialized[:, None], self.best_feet, feet[..., 0])
        self.progress_anchor = torch.where(self.initialized, self.progress_anchor, base[:, 0])
        dx = (base[:, 0] - self.best_base).clamp_min(0.)
        foot_dx = (feet[..., 0] - self.best_feet).clamp_min(0.)
        self.best_base = torch.maximum(self.best_base, base[:, 0])
        previous_best_feet = self.best_feet
        self.best_feet = torch.maximum(previous_best_feet, feet[..., 0])
        wall_forces = torch.stack([filtered_force(env.scene.sensors[name]) for name in p["wheel_sensors"]], dim=1)
        trigger_force = torch.stack([
            torch.linalg.vector_norm(filtered_force(env.scene.sensors[name]), dim=-1)
            for name in p["trigger_sensors"]
        ], dim=1).amax(dim=1)
        base_force = torch.linalg.vector_norm(filtered_force(env.scene.sensors[p["base_sensor"]]), dim=-1)
        far = wall_x + p["wall_thickness"] / 2
        above = feet[..., 2] - p["foot_radius"] >= wall_h - .01
        wall = env.command_manager.get_term(p["command_name"]).wall_episode
        lane = wall & (base[:, 1].abs() < p["lane_half_width"])
        crossing = self.initialized[:, None] & (self.previous_feet_x <= far) & (feet[..., 0] > far) & (above | (self.best_lift >= 0.95)) & (feet[..., 1].abs() < p["wall_length"] / 2)
        new_crossing = crossing & ~self.crossed & lane[:, None]
        new_crossing[:, 2:] &= self.crossed[:, :2].all(dim=1)[:, None]
        self.crossed |= new_crossing
        self.previous_feet_x[:] = feet[..., 0]
        self.initialized[:] = True
        far_1d = far[:, 0] if getattr(far, "ndim", 0) > 0 else far
        cleared = (base[:, 0] > far_1d + p["base_margin"]) & (feet[..., 0] > far + p["foot_margin"]).all(dim=1)
        advanced = (self.best_base - self.progress_anchor >= p["stall_distance"]) | (new_crossing.sum(dim=1) > 0)
        self.progress_anchor = torch.where(advanced, self.best_base, self.progress_anchor)
        # 清墙后停止累积停滞时间，避免惩罚墙后减速停机的行为。
        self.stall_time = torch.where(advanced | cleared, 0., self.stall_time + env.step_dt)
        self.values["stall"] = ((self.stall_time - p["stall_grace"]) / p["stall_ramp"]).clamp(0., 1.)
        self.stage, self.elapsed, self.triggered = response_transition(
            self.stage, self.elapsed, trigger_force * wall, self.crossed, cleared & lane,
            self.triggered, env.step_dt, p["contact_threshold"], p["response_timeout"],
        )
        active = ((self.stage == 1) | (self.stage == 2)) & lane
        self.base_contact_time = torch.where(
            active & (base_force > p["contact_threshold"]), self.base_contact_time + env.step_dt, 0.,
        )
        self.stage = torch.where(self.base_contact_time > p["max_base_contact_time"], 4, self.stage)
        active &= self.stage != 4
        self.values["stall"] *= wall
        self.values["climbing"] = active
        # 抬头（pitch 向上）不能当作抬腿/搭顶的替代手段：攀爬阶段显式约束俯仰，
        # 并让抬轮类奖励按抬头程度衰减，避免"后轮驱动 + 机身仰起"的路子刷分。
        nose_up = -data.projected_gravity_b[:, 0]  # = sin(pitch)，抬头为正
        self.values["pitch_penalty"] = (nose_up - p.get("max_pitch", 0.20)).clamp_min(0.).clamp_max(0.6) * active
        pitch_gate = torch.exp(-.5 * (nose_up.clamp_min(0.) / p.get("lift_pitch_sigma", 0.18)).square())
        near = (feet[..., 0] - wall_x).abs() < p["wall_thickness"] / 2 + p["near_margin"]
        # 保留每只轮在本次靠墙期间的首次接触步。退离墙面或越过远沿后释放优先级。
        loaded = torch.linalg.vector_norm(wall_forces, dim=-1) > p["contact_threshold"]
        pending = near & ~self.crossed & lane[:, None]
        self.touch_step = torch.where(pending, self.touch_step, 0)
        now = env.common_step_counter + 1
        self.touch_step = torch.where(pending & loaded & (self.touch_step == 0), now, self.touch_step)
        waiting = (self.touch_step > 0) & active[:, None]
        waiting[:, 2:] &= self.crossed[:, :2].all(dim=1)[:, None]
        first = torch.where(waiting, self.touch_step, now + 1).amin(dim=1)
        eligible = waiting & (self.touch_step == first[:, None])
        self.values["swing_eligible"] = eligible
        # 每轮首次达到更高净空时计分，允许抵墙时原地抬腿；反复抬落不会重复得分。
        preparing = near & lane[:, None] & (feet[..., 0] <= far) & ~self.crossed
        lift_fraction = ((lift_height - p["foot_radius"]) / (wall_h + p["clearance_margin"])).clamp(0., 1.)
        # 轮子在墙前至墙后沿之间刷新最远位置时，按实际抬高比例奖励这段位移。
        start = far - p["wall_thickness"] - p["near_margin"]
        travel = self.best_feet.clamp(start, far) - previous_best_feet.clamp(start, far)
        guide = travel / (far - start) * lift_fraction * near * lane[:, None]
        self.values["traverse_guide"] = (guide * eligible).sum(dim=1) / env.step_dt * pitch_gate
        best_lift = torch.maximum(self.best_lift, lift_fraction * preparing)
        lift_gain = (best_lift - self.best_lift) * eligible
        self.values["lift_progress"] = (lift_gain.sum(dim=1) / env.step_dt) * upright_gate * pitch_gate
        # 持续抬轮分：抬到一半也按完成比例给分，避免只有接近墙顶那一刻才有梯度。
        self.values["lift_hold"] = (lift_fraction * preparing * eligible).sum(dim=1) / 2 * upright_gate * pitch_gate
        self.best_lift = best_lift
        target_speed = env.command_manager.get_command(p["command_name"])[:, 0].clamp_min(0.05)
        forward = (dx / (env.step_dt * target_speed)).clamp(0., 1.)
        foot_forward = (foot_dx / (env.step_dt * target_speed[:, None])).clamp(0., 1.)
        contact = env.scene.sensors[p["contact_cfg"].name].data.current_contact_time[:, p["contact_cfg"].body_ids] > 0.
        # 顺序事件只在首次达成时付分。按墙面向上反力区分搭顶承重与碰到竖直墙面。
        wheel_x = feet[..., 0]
        wheel_bottom = feet[..., 2] - p["foot_radius"]
        ground = contact & (wheel_bottom.abs() < p["support_tolerance"])
        supported_top = ((wheel_x - wall_x).abs() <= p["wall_thickness"] / 2 + .01)
        supported_top &= (wheel_bottom - wall_h).abs() < p["support_tolerance"]
        supported_top &= wall_forces[..., 2] > p["contact_threshold"]
        near_face = far - p["wall_thickness"]
        # 同轴另一轮贴地追到墙根。先触墙轮已经过墙时也继续引导，直到跟进轮接手抬升。
        partner = [1, 0, 3, 2]
        follow = (eligible | self.crossed)[:, partner] & ~eligible & ~self.crossed & ground
        follow &= active[:, None] & (self.stage[:, None] == torch.tensor([1, 1, 2, 2], device=env.device))
        approach_end = near_face - p["foot_radius"]
        gain = self.best_feet.clamp(max=approach_end) - previous_best_feet.clamp(max=approach_end)
        hind_support = ground[:, 2:] & (wheel_x[:, 2:] < near_face)
        front_support = ground[:, :2] & (wheel_x[:, :2] > far)
        # 后腿仍在近侧支撑时，每只前轮首次搭顶承重只计一次。
        front_top = supported_top[:, :2] & (lane & hind_support.all(dim=1) & (self.climb_step == 0))[:, None]
        self.values["front_top"] = (front_top & ~self.front_top_seen).float().sum(dim=1) / env.step_dt
        self.front_top_seen |= front_top
        # "搭顶"只要求前轮比后轮高，不能用机身抬头来满足（原来用 projected_gravity_b[:,0] < -0.05，
        # 等于强制抬头，正是俯仰异常的来源）。
        front_above_hind = feet[:, :2, 2].mean(dim=1) > feet[:, 2:, 2].mean(dim=1) + .02
        mounted = (supported_top[:, :2].all(dim=1) & hind_support.all(dim=1) & front_above_hind)
        straddled = (front_support.all(dim=1) & hind_support.all(dim=1)
                     & ((base[:, 0] - p["wall_x"]).abs() < .25)
                     & (base[:, 2] > p["wall_height"] + .08))
        hind_landed = ground[:, 2:] & (wheel_x[:, 2:] > far + p["foot_margin"])
        one_hind = (hind_landed.sum(dim=1) == 1) & (base[:, 0] > far_1d)
        self.all_ground = ground.all(dim=1)
        # 两轮可以错时搭顶或同时落地，允许跳过未采样到的瞬间。
        front_across = self.crossed[:, :2].all(dim=1)
        ordered = torch.stack((mounted, straddled & front_across, one_hind & front_across,
                               cleared & self.all_ground & self.crossed.all(dim=1)), dim=1)
        previous_step = self.climb_step
        for index in range(4):
            advance = (previous_step <= index) & ordered[:, index] & lane
            self.climb_step = torch.where(advance, index + 1, self.climb_step)
        self.values["sequence"] = (self.climb_step - previous_step).float() / env.step_dt
        # 顶部承重时的向前滚动，以及骑跨期间远侧前轮承重下的前移。
        pulling = ((self.climb_step <= 1) & supported_top[:, :2].any(dim=1) & hind_support.any(dim=1))
        transfer = (self.climb_step == 2) & front_support.any(dim=1) & hind_support.any(dim=1)
        self.values["transfer"] = dx * lane * (pulling | transfer) / env.step_dt
        hip = data.joint_pos[:, p["hip_cfg"].joint_ids] - data.default_joint_pos[:, p["hip_cfg"].joint_ids]
        signs = torch.tensor(p["hip_outward_signs"], device=env.device)
        hip_score = torch.exp(-.5 * ((hip * signs - p["hip_target"]) / p["hip_sigma"]).square())
        lift_error = lift_height - (wall_h + p["foot_radius"] + p["clearance_margin"])
        lift_score = (torch.exp(-.5 * (lift_error / p["lift_sigma"]).square())
                      * upright_gate[:, None] * pitch_gate[:, None])
        # 触墙优先轮可以在任意步态相位抬升。计分要求该轮刷新高度或前向位置。
        motion = torch.maximum(foot_forward, lift_gain / env.step_dt).clamp(0., 1.)
        self.values["hip"] = (hip_score * eligible * forward[:, None]).sum(dim=1) / eligible.sum(dim=1).clamp_min(1)
        self.values["lift"] = (lift_score * eligible * motion).sum(dim=1) / 2
        self.values["clear"] = new_crossing.float().sum(dim=1) * self.triggered / env.step_dt
        # Signed rolling speed in world +X is omega_y * radius; no hardcoded joint signs.
        omega = data.body_ang_vel_w[:, feet_ids]
        rolling = omega[..., 1] * p["foot_radius"]
        # 按首次净位移付分，越接近命令速度收益越高；往返踏步或原地空转不计分。
        pace = (gain / (env.step_dt * target_speed[:, None])).clamp(0., 1.)
        self.values["partner_advance"] = (gain * pace * follow * (rolling > 0.)).sum(dim=1) / env.step_dt
        # 所有轮子均在地面、向前滚动且机身刷新前进位置时才发放平地奖励。
        command = env.command_manager.get_command(p["command_name"])
        straight = ~wall & (command[:, 0] > 0.) & (command[:, 1] == 0.) & (command[:, 2] == 0.)
        flat = straight | (wall & ((self.stage == 0) | (self.stage == 3)))
        roll_fraction = (rolling / target_speed[:, None]).clamp(0., 1.).amin(dim=1)
        self.values["flat_roll"] = flat * self.all_ground * forward * roll_fraction
        # 只在对应轮接触墙面时提高轮缘速度目标。位移和抬升均采用历史最高值，原地空转没有收益。
        target = target_speed[:, None] * p["contact_speed_gain"]
        drive_score = torch.exp(-.5 * ((rolling - target) / p["wheel_speed_sigma"]).square())
        self.values["wheel"] = (drive_score * (rolling > 0.) * loaded * eligible * motion).sum(dim=1) / 2
        self.values["progress"] = dx * active / env.step_dt
        normal = torch.zeros_like(wall_forces)
        normal[..., 2] = 1.
        magnitude = torch.linalg.vector_norm(wall_forces, dim=-1, keepdim=True)
        normal = torch.where(magnitude > p["contact_threshold"], wall_forces / magnitude.clamp_min(1e-6), normal)
        tangent = contact_tangent_velocity(
            data.body_lin_vel_w[:, feet_ids], omega, data.body_pos_w[:, feet_ids],
            data.body_com_pos_w[:, feet_ids], normal, p["foot_radius"],
        )
        self.values["flat_slip"] = (torch.linalg.vector_norm(tangent, dim=-1) * ground).mean(dim=1) * flat
        # 贴竖直墙正转时，接触点沿墙向下滑。只对伴随推进的这部分滑速给少量余量。
        assist = loaded & eligible & (normal[..., 0] < -0.5) & (rolling > 0.)
        allowance = torch.minimum((-tangent[..., 2]).clamp_min(0.), target_speed[:, None] * (p["contact_speed_gain"] - 1.))
        slip = torch.linalg.vector_norm(tangent, dim=-1) - allowance * assist * motion
        self.values["slip"] = (slip.clamp_min(0.) * contact).mean(dim=1) * active
        self.values["collision"] = (base_force - p["contact_threshold"]).clamp_min(0.).clamp(max=p["collision_force_cap"]) * active
        # 无碰撞跨越也需要落地引导，按当前清墙几何条件发放。
        recovery = cleared & lane & (self.stage != 4)
        upright = (-data.projected_gravity_b[:, 2]).clamp(0., 1.)
        self.values["recovery"] = recovery * upright * torch.exp(-data.root_ang_vel_b.square().sum(dim=1))

    def __call__(self, env, feet_cfg, hip_cfg, contact_cfg, wheel_sensors, trigger_sensors, base_sensor,
                 wall_x, wall_height, wall_thickness, wall_length, foot_radius, clearance_margin,
                 contact_threshold, response_timeout, max_base_contact_time, base_margin, foot_margin,
                 lane_half_width, near_margin, support_tolerance, stall_distance, stall_grace, stall_ramp, hip_outward_signs, hip_target, hip_sigma,
                 lift_sigma, wheel_speed_sigma, contact_speed_gain, collision_force_cap, command_name,
                 nominal_base_height=0.365, lift_upright_sigma=0.35,
                 max_pitch=0.20, lift_pitch_sigma=0.18):
        self.evaluate(env)
        return self.values["hip"]


def wall_motion_component(env, component):
    state = env.reward_manager.get_term_cfg("wall_response_hip").func
    state.evaluate(env)
    return state.values[component]


def wall_response_failed(env):
    state = env.reward_manager.get_term_cfg("wall_response_hip").func
    state.evaluate(env)
    return state.stage == 4
