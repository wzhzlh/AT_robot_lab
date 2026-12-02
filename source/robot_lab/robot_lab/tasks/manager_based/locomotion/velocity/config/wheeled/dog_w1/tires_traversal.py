"""Detect complete, commanded traversal of generated tire groups."""

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply

from .phase_observations import DogW1Phase, moving_command
from .rewards import phase_gait_targets, stepping_command

# Shared with the mesh generator: one group contains four flat annular tires.
TIRE_OUTER_RADIUS = 0.275
TIRE_INNER_RADIUS = 0.215  # 中心孔直径 43 cm
TIRE_SPACING = 2 * TIRE_OUTER_RADIUS  # 相邻轮胎外沿相接
TIRE_HEIGHT = 0.155


def tire_approach_mask(wheel_xy, tire_centers, command_xy, heading, approach_distance,
                       wheel_radius, translation_threshold, ahead_only=True, per_tire=False):
    """Intersect a short commanded wheel path with tire annuli expanded by wheel radius.

    This is a horizontal circular approximation of the polygonal collision mesh,
    not a contact sensor. Empty holes qualify only if their rim is within reach.
    All positions are world-frame; commands are body-frame.
    """
    speed = torch.linalg.vector_norm(command_xy, dim=-1)
    cosine, sine = torch.cos(heading), torch.sin(heading)
    velocity = torch.stack((cosine * command_xy[:, 0] - sine * command_xy[:, 1],
                            sine * command_xy[:, 0] + cosine * command_xy[:, 1]), dim=-1)
    direction = velocity / speed.clamp_min(1.e-6)[:, None]
    relative = wheel_xy[:, :, None, :] - tire_centers[:, None, :, :]
    along = (relative * direction[:, None, None, :]).sum(dim=-1)
    closest_t = (-along).clamp(0.0, approach_distance)
    closest = relative + closest_t[..., None] * direction[:, None, None, :]
    endpoint = relative + approach_distance * direction[:, None, None, :]
    minimum = torch.linalg.vector_norm(closest, dim=-1)
    maximum = torch.maximum(torch.linalg.vector_norm(relative, dim=-1),
                            torch.linalg.vector_norm(endpoint, dim=-1))
    hit = (minimum <= TIRE_OUTER_RADIUS + wheel_radius)
    hit &= maximum >= max(0.0, TIRE_INNER_RADIUS - wheel_radius)
    if ahead_only:
        hit &= along <= 0.0  # Stop rewarding a tire once its center is behind this wheel.
    hit &= (speed > translation_threshold)[:, None, None]
    return hit if per_tire else (hit.sum(dim=-1) > 0)


def tire_rolling_progress(env, asset_cfg, joint_cfg, sensor_cfg, command_name, wheel_radius,
                          translation_threshold, yaw_threshold, slip_std):
    """Reward commanded forward/backward motion supported by wheels rolling in that direction."""
    data = env.scene[asset_cfg.name].data
    command = env.command_manager.get_command(command_name)
    longitudinal = command[:, 0]
    direction_sign = torch.sign(longitudinal)
    target_speed = longitudinal.abs().clamp_min(translation_threshold)
    forward = torch.stack((torch.cos(data.heading_w), torch.sin(data.heading_w)), dim=-1)
    axis = torch.zeros_like(data.body_pos_w[:, asset_cfg.body_ids])
    axis[..., 2] = 1.0
    axle = quat_apply(data.body_quat_w[:, asset_cfg.body_ids], axis)
    rolling = wheel_radius * data.joint_vel[:, joint_cfg.joint_ids, None] * torch.stack(
        (axle[..., 1], -axle[..., 0]), dim=-1,
    )
    rolling_forward = (rolling * forward[:, None, :]).sum(dim=-1) * direction_sign[:, None]
    wheel_forward = (data.body_lin_vel_w[:, asset_cfg.body_ids, :2] * forward[:, None, :]).sum(dim=-1)
    slip = rolling_forward - wheel_forward * direction_sign[:, None]
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.
    wheel_score = (rolling_forward / target_speed[:, None]).clamp(0., 1.)
    wheel_score *= contact * torch.exp(-(slip / slip_std).square())
    progress = (data.root_lin_vel_b[:, 0] * direction_sign / target_speed).clamp(0., 1.)
    moving = moving_command(command, translation_threshold, yaw_threshold)
    return wheel_score.mean(dim=1) * progress * moving * (longitudinal.abs() >= translation_threshold)


def clear_wheel_ground(env, names, tolerance):
    floor = env.scene.env_origins[:, 2:3]
    return torch.stack([
        (env.scene.sensors[name].data.ray_hits_w[..., 2] - floor).abs().amax(dim=1) < tolerance
        for name in names
    ], dim=1)


def flat_wheel_support(env, sensor_cfg, command_name, flat_roll, lateral_gait_threshold=None):
    """Charge for airborne wheels on clear floor during straight rolling only."""
    command = env.command_manager.get_command(command_name)
    moving = moving_command(command, flat_roll["min_speed"], flat_roll["yaw_threshold"])
    if lateral_gait_threshold is not None:
        # Turning and lateral translation have their own gait; do not punish lifted wheels.
        moving = moving & ~stepping_command(command, lateral_gait_threshold, flat_roll["yaw_threshold"])
    clear = clear_wheel_ground(env, flat_roll["sensor_name"], flat_roll["max_relief"])
    airborne = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] <= 0.
    return (clear & airborne).float().mean(dim=1) * moving


def tire_standing_posture(env, asset_cfg, sensor_cfg, wheel_cfg, command_name,
                          translation_threshold, yaw_threshold, support_tolerance, slow_max_speed=None,
                          flat_half_extent=0.65, rolling_joint_velocity_weight=0.02, terrain_sensor_cfg=None,
                          wheel_ground_sensors=None, uneven_posture_scale=0.25, lateral_gait_threshold=None):
    """Favor nominal posture on level support, allowing different leg lengths on tires."""
    data = env.scene[asset_cfg.name].data
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.
    height = data.body_pos_w[:, wheel_cfg.body_ids, 2]
    high = torch.where(contact, height, torch.full_like(height, -float("inf"))).max(dim=1).values
    low = torch.where(contact, height, torch.full_like(height, float("inf"))).min(dim=1).values
    uneven = ((high - low) / support_tolerance).clamp(0., 1.)
    # Keep a weak posture target during uneven support or when contacts are still being established.
    posture_scale = torch.where(contact.all(dim=1), 1. - 0.8 * uneven, torch.full_like(uneven, 0.2))
    error = data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]
    command = env.command_manager.get_command(command_name)
    idle = ~moving_command(command, translation_threshold, yaw_threshold)
    # 横移/偏航时腿要按相位摆动：保留很弱的回正，别再锁住标称站姿。
    gate = torch.full_like(uneven, 1.0)
    if lateral_gait_threshold is not None:
        gate = torch.where(stepping_command(command, lateral_gait_threshold, yaw_threshold),
                           torch.full_like(gate, 0.25), gate)
    posture_error = error.square().mean(dim=1)
    penalty = posture_error * posture_scale * idle
    if wheel_ground_sensors is not None:
        # Sensor order and joint triples are both FR, FL, RR, RL.
        flat_legs = clear_wheel_ground(env, wheel_ground_sensors, support_tolerance)
        if error.shape[1] != 3 * len(wheel_ground_sensors):
            raise ValueError("Parking posture requires three ordered joints per wheel ground sensor.")
        slow_limit = translation_threshold if slow_max_speed is None else slow_max_speed
        slow = ((torch.linalg.vector_norm(command[:, :2], dim=1) <= slow_limit)
                & (command[:, 2].abs() <= slow_limit))
        # At cruising speed hold only clear legs. At low speed retain a weak target on the tire itself.
        scale = torch.where(flat_legs, 1.0, uneven_posture_scale * slow[:, None])
        squared = error.reshape(env.num_envs, -1, 3).square() * scale[:, :, None]
        weighted_error = squared.reshape(env.num_envs, -1)
        leg_velocity = data.joint_vel[:, asset_cfg.joint_ids].reshape(env.num_envs, -1, 3)
        motion = (leg_velocity.square().clamp(max=25.0) * scale[:, :, None]).mean(dim=(1, 2))
        nominal = weighted_error.mean(dim=1) + weighted_error.max(dim=1).values
        return (nominal + rolling_joint_velocity_weight * motion) * torch.where(slow | idle, 1.0, 0.25) * gate
    if terrain_sensor_cfg is not None:
        # Ground geometry still identifies a level patch when a wheel loses contact.
        ground = env.scene.sensors[terrain_sensor_cfg.name].data.ray_hits_w[..., 2]
        relief = ground.max(dim=1).values - ground.min(dim=1).values
        level = relief < support_tolerance
        # A single splayed joint should matter even when the other eleven are nominal.
        level_penalty = posture_error + error.square().max(dim=1).values
        penalty = torch.where(idle & level, level_penalty, penalty)
    if slow_max_speed is not None:
        speed_x = command[:, 0].abs()
        straight = (command[:, 1].abs() < translation_threshold) & (command[:, 2].abs() < yaw_threshold)
        slow_roll = (speed_x >= translation_threshold) & (speed_x <= slow_max_speed) & straight
        # Check the actual wheels and the base so the leg penalty releases before the tire edge.
        origin_xy = env.scene.env_origins[:, :2]
        base_inside = ((data.root_pos_w[:, :2] - origin_xy).abs() < flat_half_extent).all(dim=1)
        wheel_xy = data.body_pos_w[:, wheel_cfg.body_ids, :2] - origin_xy[:, None, :]
        wheels_inside = (wheel_xy.abs() < flat_half_extent).all(dim=-1).all(dim=-1)
        leg_speed = data.joint_vel[:, asset_cfg.joint_ids].square().mean(dim=1).clamp(max=25.0)
        roll_penalty = posture_error + rolling_joint_velocity_weight * leg_speed
        # Keep the roll penalty weaker than the parking posture target.
        penalty += 0.5 * roll_penalty * (slow_roll & base_inside & wheels_inside)
    return penalty * gate


class TireTraversalTracker:
    def __init__(self, num_envs, num_groups, device):
        self.active = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.axis = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.sign = torch.ones(num_envs, device=device)
        self.previous = torch.zeros(num_envs, 2, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.visited = torch.zeros(num_envs, num_groups, dtype=torch.bool, device=device)

    def reset(self, env_ids):
        self.active[env_ids] = -1
        self.initialized[env_ids] = False
        self.visited[env_ids] = False

    def update(self, position, velocity_command, centers, half_extent, min_speed, failed):
        count = position.shape[0]
        ids = torch.arange(count, device=position.device)
        moving = torch.linalg.vector_norm(velocity_command, dim=1) >= min_speed
        relative = position[:, None, :] - centers
        prior = self.previous[:, None, :] - centers
        axis = velocity_command.abs().argmax(dim=1)
        sign = torch.sign(velocity_command.gather(1, axis[:, None]).squeeze(1))
        forward = relative.gather(2, axis[:, None, None].expand(-1, centers.shape[1], 1)).squeeze(2) * sign[:, None]
        old_forward = prior.gather(2, axis[:, None, None].expand(-1, centers.shape[1], 1)).squeeze(2) * sign[:, None]
        lateral = relative.gather(2, (1 - axis)[:, None, None].expand(-1, centers.shape[1], 1)).squeeze(2)
        old_lateral = prior.gather(2, (1 - axis)[:, None, None].expand(-1, centers.shape[1], 1)).squeeze(2)
        # A shared boundary may round differently when measured from the two centers.
        tolerance = 1.e-5
        entry = (old_forward < -half_extent - tolerance) & (forward >= -half_extent - tolerance)
        entry &= forward < half_extent - tolerance
        entry &= (lateral.abs() < half_extent) & (old_lateral.abs() < half_extent) & ~self.visited
        entry &= (moving & self.initialized & ~failed)[:, None]
        group = self.active.clamp_min(0)
        current = relative[ids, group]
        previous = prior[ids, group]
        along = current.gather(1, self.axis[:, None]).squeeze(1) * self.sign
        before = previous.gather(1, self.axis[:, None]).squeeze(1) * self.sign
        side = current.gather(1, (1 - self.axis)[:, None]).squeeze(1)
        command_forward = velocity_command.gather(1, self.axis[:, None]).squeeze(1) * self.sign
        active = self.active >= 0
        valid = moving & (command_forward >= min_speed) & ~failed & (side.abs() < half_extent)
        success = active & valid & (before < half_extent - tolerance) & (along >= half_extent - tolerance)
        self.visited[ids, group] |= success
        cancel = active & (~valid | (along < -half_extent))
        self.active = torch.where(success | cancel, -1, self.active)
        # Crossing out of one group can enter the next group in the same step.
        has_entry = (self.active < 0) & entry.any(dim=1)
        chosen = entry.float().argmax(dim=1)
        self.active = torch.where(has_entry, chosen, self.active)
        self.axis = torch.where(has_entry, axis, self.axis)
        self.sign = torch.where(has_entry, sign, self.sign)
        self.previous.copy_(position)
        self.initialized[:] = True
        return success


class TireObstacleClimbReward(ManagerTermBase):
    """One bounded response per wheel/tire/episode, sharing the observation clock."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        bodies = cfg.params["asset_cfg"]
        joints = cfg.params["joint_cfg"]
        sensor = cfg.params["sensor_cfg"]
        names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        if (not bodies.preserve_order or not joints.preserve_order or not sensor.preserve_order
                or list(bodies.body_names) != names or list(sensor.body_names) != names
                or list(joints.joint_names) != [name + "_joint" for name in names]):
            raise ValueError("TireObstacleClimbReward requires matching ordered wheel bodies, joints and contacts.")
        p = cfg.params
        for name in ("response_duration", "reward_budget", "speed_reference", "lift_std",
                     "progress_reference", "slip_std", "wheel_radius"):
            if p.get(name, 1.0) <= 0:
                raise ValueError(f"TireObstacleClimbReward {name} must be positive.")
        if p.get("approach_distance", 0.12) < 0 or p.get("lift_clearance", 0.03) < 0:
            raise ValueError("Tire approach distance and clearance must be nonnegative.")
        if p.get("speed_weight", 0.6) < 0 or p.get("lift_weight", 2.0) < 0:
            raise ValueError("Bounded tire guidance requires nonnegative component weights.")
        self.env = env
        self.centers = torch.as_tensor(env.scene.terrain.cfg.terrain_generator.group_centers,
                                       dtype=torch.float, device=env.device)
        self.offsets = self.centers.new_tensor([
            [-TIRE_SPACING / 2, -TIRE_SPACING / 2], [TIRE_SPACING / 2, -TIRE_SPACING / 2],
            [-TIRE_SPACING / 2, TIRE_SPACING / 2], [TIRE_SPACING / 2, TIRE_SPACING / 2],
        ])
        shape = (env.num_envs, 4)
        self.triggered = torch.zeros(*shape, self.centers.shape[2] * 4, dtype=torch.bool, device=env.device)
        self.active = torch.full(shape, -1, dtype=torch.long, device=env.device)
        self.time_left = torch.zeros(*shape, device=env.device)
        self.earned = torch.zeros(*shape, device=env.device)
        self.direction = torch.zeros(*shape, 2, device=env.device)
        self.previous = torch.zeros(env.num_envs, 2, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.env_ids = torch.arange(env.num_envs, device=env.device)[:, None]
        self.wheel_ids = torch.arange(4, device=env.device)[None, :]
        self.clock = DogW1Phase(cfg, env)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.triggered[ids] = False
        self.active[ids] = -1
        self.time_left[ids] = 0.0
        self.earned[ids] = 0.0
        self.direction[ids] = 0.0
        self.initialized[ids] = False
        self.clock.reset(env_ids)

    def __call__(self, env, asset_cfg, joint_cfg, sensor_cfg, command_name,
                 cycle_time, stop_cycle_time, stop_duration, translation_threshold, yaw_threshold,
                 stance_ratio, phase_offset=0.5, approach_distance=0.12, ahead_only=True,
                 response_duration=0.8, reward_budget=0.4, speed_reference=22.0,
                 wheel_radius=0.0765, speed_weight=0.6, lift_weight=2.0,
                 lift_clearance=0.03, lift_std=0.05, progress_threshold=0.02,
                 progress_reference=0.2, contact_threshold=1.0, slip_std=0.3, phase_lift=True, command_speed_target=False):
        self.clock(env, command_name, cycle_time, stop_cycle_time, stop_duration,
                   translation_threshold, yaw_threshold)
        terrain = env.scene.terrain
        centers = self.centers[terrain.terrain_levels, terrain.terrain_types] + terrain.env_origins[:, None, :2]
        tires = (centers[:, :, None, :] + self.offsets[None, None, :, :]).flatten(1, 2)
        data = env.scene[asset_cfg.name].data
        positions = data.body_pos_w[:, asset_cfg.body_ids]
        command = env.command_manager.get_command(command_name)
        speed = torch.linalg.vector_norm(command[:, :2], dim=-1)
        c, s = torch.cos(data.heading_w), torch.sin(data.heading_w)
        velocity = torch.stack((c * command[:, 0] - s * command[:, 1],
                                s * command[:, 0] + c * command[:, 1]), dim=-1)
        direction = velocity / speed.clamp_min(1.e-6)[:, None]
        hits = tire_approach_mask(positions[..., :2], tires, command[:, :2], data.heading_w,
                                 approach_distance, wheel_radius, translation_threshold, ahead_only,
                                 per_tire=True)
        candidates = hits & ~self.triggered
        distances = torch.linalg.vector_norm(positions[:, :, None, :2] - tires[:, None, :, :], dim=-1)
        selected = torch.where(candidates, distances, torch.full_like(distances, float("inf"))).argmin(dim=-1)
        start = (self.active < 0) & candidates.any(dim=-1)
        self.active = torch.where(start, selected, self.active)
        self.triggered[self.env_ids, self.wheel_ids, selected] |= start
        self.time_left = torch.where(start, response_duration, self.time_left)
        self.earned = torch.where(start, 0.0, self.earned)
        self.direction = torch.where(start[..., None], direction[:, None, :], self.direction)

        center = tires[self.env_ids, self.active.clamp_min(0)]
        relative = positions[..., :2] - center
        along = (relative * self.direction).sum(dim=-1)
        lateral = (relative[..., 0] * self.direction[..., 1] - relative[..., 1] * self.direction[..., 0]).abs()
        alignment = (self.direction * direction[:, None, :]).sum(dim=-1)
        active = ((self.active >= 0) & (self.time_left > 0) & (speed > translation_threshold)[:, None]
                  & (alignment > 0.5) & (along < TIRE_OUTER_RADIUS + wheel_radius)
                  & (along > -TIRE_OUTER_RADIUS - wheel_radius - 2 * approach_distance)
                  & (lateral < TIRE_OUTER_RADIUS + wheel_radius))

        # Require both measured base motion and displacement: leg extension alone is not progress.
        displacement = data.root_pos_w[:, :2] - self.previous
        measured = (data.root_lin_vel_w[:, None, :2] * self.direction).sum(dim=-1)
        delta_speed = (displacement[:, None, :] * self.direction).sum(dim=-1) / env.step_dt
        progress = torch.minimum(measured, delta_speed).clamp_min(0.0)
        progress_ok = (progress > progress_threshold) & self.initialized[:, None]
        progress_score = (progress / progress_reference).clamp(0.0, 1.0) * progress_ok
        self.previous.copy_(data.root_pos_w[:, :2])
        self.initialized[:] = True

        # Current URDF: all wheel joint axes are local +Z. Rotate each axle into world frame.
        local_axle = torch.zeros_like(positions)
        local_axle[..., 2] = 1.0
        axle = quat_apply(data.body_quat_w[:, asset_cfg.body_ids], local_axle)
        omega = data.joint_vel[:, joint_cfg.joint_ids]
        rolling = wheel_radius * omega[..., None] * torch.stack((axle[..., 1], -axle[..., 0]), dim=-1)
        rolling_forward = (rolling * self.direction).sum(dim=-1)
        wheel_forward = (data.body_lin_vel_w[:, asset_cfg.body_ids, :2] * self.direction).sum(dim=-1)
        contact_data = env.scene.sensors[sensor_cfg.name].data
        contact = ((contact_data.current_contact_time[:, sensor_cfg.body_ids] > 0.0)
                   & (torch.linalg.vector_norm(contact_data.net_forces_w[:, sensor_cfg.body_ids], dim=-1) > contact_threshold))
        speed_target = wheel_radius * speed_reference
        if command_speed_target:
            speed_target = speed.clamp(translation_threshold, speed_target)[:, None]
        speed_score = torch.exp(-((rolling_forward - speed_target) / speed_target).square())
        slip_score = torch.exp(-((rolling_forward - wheel_forward) / slip_std).square())
        drive = speed_score * slip_score * contact * (rolling_forward > 0.0) * progress_score

        # Target the actual tire top; excessive height loses reward.
        bottom = positions[..., 2] - env.scene.env_origins[:, 2:3] - wheel_radius
        target = TIRE_HEIGHT + lift_clearance
        lift_score = torch.exp(-((bottom - target) / lift_std).square())
        if phase_lift:
            stance, envelope = phase_gait_targets(self.clock.phase, stance_ratio, 1.0, phase_offset, 0.0)
            lift = lift_score * (~stance) * envelope
        else:
            # Lift only the wheel approaching this tire. Release after reaching its center.
            lift = lift_score * (~contact) * (along <= 0.)
        raw = (speed_weight * drive + lift_weight * lift) * active
        # Budget is integrated per wheel before the mean and outer RewardTerm weight.
        duration = self.time_left.clamp(0.0, env.step_dt)
        increment = torch.minimum(raw * duration, (reward_budget - self.earned).clamp_min(0.0))
        self.earned += increment
        self.time_left = (self.time_left - env.step_dt).clamp_min(0.0)
        finished = ~active | (self.time_left <= 0) | (self.earned >= reward_budget)
        self.active = torch.where(finished, -1, self.active)
        return increment.mean(dim=1) / env.step_dt


class TireTraversalReward(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        centers = terrain.cfg.terrain_generator.group_centers
        self.centers = torch.as_tensor(centers, dtype=torch.float, device=env.device)
        self.tracker = TireTraversalTracker(env.num_envs, self.centers.shape[2], env.device)

    def reset(self, env_ids=None):
        self.tracker.reset(slice(None) if env_ids is None else env_ids)

    def __call__(self, env, command_name, half_extent, min_speed):
        terrain = env.scene.terrain
        centers = self.centers[terrain.terrain_levels, terrain.terrain_types] + terrain.env_origins[:, None, :2]
        robot = env.scene["robot"]
        heading = robot.data.heading_w
        command = env.command_manager.get_command(command_name)
        cosine, sine = torch.cos(heading), torch.sin(heading)
        velocity = torch.stack((cosine * command[:, 0] - sine * command[:, 1],
                                sine * command[:, 0] + cosine * command[:, 1]), dim=1)
        success = self.tracker.update(robot.data.root_pos_w[:, :2], velocity, centers, half_extent,
                                      min_speed, env.termination_manager.terminated)
        return success.float() / env.step_dt
