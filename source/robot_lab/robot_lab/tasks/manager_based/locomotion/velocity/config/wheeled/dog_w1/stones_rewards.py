"""按轮接触和局部支撑面计算石块、平地的步态奖励。"""

from functools import wraps

import torch
from .rewards import PhaseContactReward, PhaseSwingClearance, standing_contact
from .stones_layout import END_X, PLATFORM_SIZE, STONE_SIZE
from .stones_planner import CLEARANCE, WHEEL_Z, braking_profile
from .stones_goal_math import (
    backward_speed_excess, base_contact_grace_failed, lane_deviation_penalty,
    lateral_speed_penalty, overspeed_excess,
)
from .tires_traversal import tire_rolling_progress


class FlatPhaseContact(PhaseContactReward):
    @wraps(PhaseContactReward.__call__)
    def __call__(self, env, **kwargs):
        return super().__call__(env, **kwargs) * env.command_manager.get_term("base_velocity").flat


class FlatSwingClearance(PhaseSwingClearance):
    @wraps(PhaseSwingClearance.__call__)
    def __call__(self, env, **kwargs):
        return super().__call__(env, **kwargs) * env.command_manager.get_term("base_velocity").flat



def flat_standing_contact(env, sensor_cfg, command_name, translation_threshold, yaw_threshold):
    """只在平地组奖励停止或直行时保持四轮接触。"""
    reward = standing_contact(
        env, command_name, sensor_cfg, translation_threshold, yaw_threshold,
    )
    return reward * env.command_manager.get_term(command_name).flat


def wheel_edge_fraction(env, ground_sensors, sensor_cfg, relief=0.10):
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0
    heights = torch.stack([env.scene.sensors[name].data.ray_hits_w[..., 2] for name in ground_sensors], dim=1)
    edge = heights.amax(dim=2) - heights.amin(dim=2) > relief
    return (edge & contact).float().sum(dim=1) / contact.sum(dim=1).clamp_min(1)


def missed_stone(env, wheel_cfg):
    wheel_z = env.scene[wheel_cfg.name].data.body_pos_w[:, wheel_cfg.body_ids, 2]
    return (wheel_z.amin(dim=1) < env.scene.env_origins[:, 2] - 0.10)


def floor_contact_fallback(env, wheel_cfg):
    """未拆分地面碰撞体前的轮心高度失败事件兜底。"""
    return missed_stone(env, wheel_cfg).float() / env.step_dt


def floor_contact(env, sensor_names, threshold=1.0, grace_s=0.04):
    """持续接触桩间地面才判定跌落，过滤碰撞求解中的单步接触尖峰。"""
    contacts = []
    for name in sensor_names:
        matrix = env.scene.sensors[name].data.force_matrix_w
        if matrix is None:
            raise RuntimeError(f"梅花桩跌落传感器 {name!r} 未生成地面过滤力矩阵。")
        contacts.append(torch.linalg.vector_norm(matrix, dim=-1).amax(dim=(1, 2)))
    force = torch.stack(contacts, dim=1).amax(dim=1)
    touching = force > threshold
    state = getattr(env, "_dog_w1_floor_contact", None)
    if state is None:
        state = {
            "elapsed": torch.zeros(env.num_envs, device=force.device),
            "failed": torch.zeros(env.num_envs, device=force.device, dtype=torch.bool),
            "step": -1,
        }
        env._dog_w1_floor_contact = state
    if state["step"] != env.common_step_counter:
        reset = env.episode_length_buf == 0
        elapsed = torch.where(reset, torch.zeros_like(state["elapsed"]), state["elapsed"])
        failed = state["failed"] & ~reset
        elapsed = torch.where(touching, elapsed + env.step_dt, torch.zeros_like(elapsed))
        failed |= elapsed >= grace_s
        state["elapsed"] = elapsed
        state["failed"] = failed
        state["step"] = env.common_step_counter
    return state["failed"]


def _foot_plan(env, asset_cfg, contact_cfg):
    """每个控制步只记录一次。计划相位只生成参考，落桩和里程碑只认真实接触。"""
    state = getattr(env, "_dog_w1_stone_foot_plan", None)
    if state is not None and state["last_step"] == env.common_step_counter:
        return state
    cmd = env.command_manager.get_term("base_velocity")
    planner = cmd.planner
    data = env.scene[asset_cfg.name].data
    feet = data.body_pos_w[:, asset_cfg.body_ids] - env.scene.env_origins[:, None]
    contact = env.scene.sensors[contact_cfg.name].data.current_contact_time[:, contact_cfg.body_ids] > 0.
    if state is None:
        state = {
            "targets": planner.targets,
            "lengths": torch.full((4,), 4, device=env.device, dtype=torch.long),
            "index": torch.zeros_like(contact, dtype=torch.long),
            "landed": torch.zeros(env.num_envs, 4, 4, device=env.device, dtype=torch.bool),
            "visited_stones": torch.zeros(env.num_envs, 6, device=env.device, dtype=torch.bool),
            "stone_complete_time": torch.full_like(cmd.speed, float("inf")),
            "fresh": torch.ones_like(cmd.flat),
            "previous_xy": feet[..., :2].clone(),
        }
        env._dog_w1_stone_foot_plan = state

    px, lift, sequence = planner.path(braking_profile(cmd.reference_x())[0])
    state["path"] = torch.stack((px, planner.side.expand_as(px) * .20, WHEEL_Z + CLEARANCE * lift), -1)
    state["trajectory_error"] = (feet - state["path"]).square().sum(-1).mean(1)
    # 只统计同侧桩顶，排除平台、侧壁和地面接触。每轮每桩只计一次。
    supported = contact & ((feet[..., 2] - WHEEL_Z).abs() < .025) & ~cmd.flat[:, None]
    distance = (feet[:, :, None, :2] - planner.centers).abs().amax(-1)
    touched = (distance <= STONE_SIZE / 2) & supported[..., None]
    new = touched.any(1) & ~state["visited_stones"]
    state["visited_stones"] |= new
    state["stone_milestone"] = new.sum(1).float() / env.step_dt
    completed = state["visited_stones"].all(1) & torch.isinf(state["stone_complete_time"])
    state["stone_complete_time"] = torch.where(
        completed, cmd.physics_ticks * env.physics_dt, state["stone_complete_time"],
    )
    lane = torch.stack((touched[:, 0, ::2], touched[:, 1, 1::2], touched[:, 2, ::2], touched[:, 3, 1::2]), 1)
    platform = supported & (feet[..., 0] >= END_X - PLATFORM_SIZE / 2)
    hits = torch.cat((lane, platform[..., None]), -1)
    state["landing"] = (hits & ~state["landed"]).any(2).float()
    state["landed"] |= hits
    # 比较同一目标下前后两帧的距离，换桩不产生跳变奖励。
    index = state["index"]
    target = planner.targets[planner.rows, index]
    delta = (target - state["previous_xy"]).norm(dim=2) - (target - feet[..., :2]).norm(dim=2)
    state["approach"] = torch.where(state["fresh"], 0., delta.mean(1)) / env.step_dt
    state["previous_xy"] = feet[..., :2].clone()
    state["fresh"].zero_()
    state["index"] = torch.maximum(sequence, state["landed"].long().sum(2)).clamp_max(3)
    state["last_step"] = env.common_step_counter
    return state


def support_loss(env, contact_cfg, grace_s=0.15):
    """惩罚桩区持续单轮/无轮支撑，保留换步瞬间的短暂单轮承重。

    回放里 Teacher 和 Student 过桩时始终至少两轮压在桩顶，只对准备落下一桩的
    那只脚抬腿；绝不出现四轮齐抬或长时间独轮支撑。原实现只在完全无支撑时扣分，
    单轮原地踏步可以无限持续，因此这里给单轮状态加一个短暂宽限期。
    """
    forces = env.scene.sensors[contact_cfg.name].data.net_forces_w[:, contact_cfg.body_ids, 2]
    num_supported = (forces > 2.0).sum(dim=1)
    state = getattr(env, "_dog_w1_support_loss", None)
    if state is None:
        state = {"elapsed": torch.zeros(env.num_envs, device=forces.device), "step": -1}
        env._dog_w1_support_loss = state
    if state["step"] != env.common_step_counter:
        reset = env.episode_length_buf == 0
        elapsed = torch.where(reset, torch.zeros_like(state["elapsed"]), state["elapsed"])
        weak = num_supported <= 1
        state["elapsed"] = torch.where(weak, elapsed + env.step_dt, torch.zeros_like(elapsed))
        state["step"] = env.common_step_counter
    x = env.scene["robot"].data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    stones = ~env.command_manager.get_term("base_velocity").flat
    return (state["elapsed"] > grace_s).float() * (x > -0.20) * stones


def flat_rolling_progress(env, asset_cfg, joint_cfg, sensor_cfg, command_name, wheel_radius,
                          translation_threshold, yaw_threshold, slip_std, stone_ratio=0.5, stone_slip_std=None):
    """两组都奖励接触轮滚动，梅花桩组使用更高倍率维持轮子跨障碍助推。"""
    args = (env, asset_cfg, joint_cfg, sensor_cfg, command_name, wheel_radius,
            translation_threshold, yaw_threshold)
    flat = env.command_manager.get_term(command_name).flat
    score = tire_rolling_progress(*args, slip_std)
    if stone_slip_std is not None:
        # 桩面仅 0.20 m，过桩时轮速与机身速度天然不同步；放宽桩组滑移容差，
        # 避免把视频里持续转动辅助跨越的轮子判成打滑而不给轮滚奖励。
        stone_score = tire_rolling_progress(*args, stone_slip_std)
        score = torch.where(flat, score, stone_score)
    return score * torch.where(flat, torch.ones_like(score), torch.full_like(score, stone_ratio))


def foothold_approach(env, asset_cfg, contact_cfg):
    return _foot_plan(env, asset_cfg, contact_cfg)["approach"] * ~env.command_manager.get_term("base_velocity").flat


def foothold_trajectory(env, asset_cfg, contact_cfg):
    return _foot_plan(env, asset_cfg, contact_cfg)["trajectory_error"] * ~env.command_manager.get_term("base_velocity").flat


def stone_landing(env, asset_cfg, contact_cfg):
    value = _foot_plan(env, asset_cfg, contact_cfg)["landing"].sum(dim=1) / env.step_dt
    return value * ~env.command_manager.get_term("base_velocity").flat


def stone_milestone(env, asset_cfg, contact_cfg):
    """每回合每根不同梅花桩首次被规划足端踩中时给一次序列进度奖励。"""
    value = _foot_plan(env, asset_cfg, contact_cfg)["stone_milestone"]
    return value * ~env.command_manager.get_term("base_velocity").flat


def left_flat_tile(env):
    cmd = env.command_manager.get_term("base_velocity")
    xy = cmd.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return cmd.flat & (xy.abs().amax(dim=1) > 3.45)


def waypoint_reward(env):
    cmd = env.command_manager.get_term("base_velocity")
    cmd.update_progress()
    # Isaac Lab 会再乘控制周期。每个有效航点固定给一分，终点给五分。
    reached = cmd.reached_this_step & ~env.termination_manager.terminated
    return reached.float() * (1.0 + 4.0 * cmd.finished) / env.step_dt


def stone_progress(env, total_distance=END_X, progress_limit=END_X):
    """按指令速度封顶奖励净前进，不能靠超速冲刺累计额外进度分。"""
    cmd = env.command_manager.get_term("base_velocity")
    x = cmd.robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    x = x.clamp(max=progress_limit)
    state = getattr(env, "_dog_w1_stone_progress", None)
    if state is None:
        state = {"best": x.clone(), "step": -1}
        env._dog_w1_stone_progress = state
    reset = env.episode_length_buf == 0
    state["best"] = torch.where(reset, x, state["best"])
    best = torch.maximum(state["best"], x)
    delta = (best - state["best"]).clamp_min(0.0)
    state["best"] = best
    commanded_delta = cmd.vel_command_b[:, 0].clamp_min(0.0) * env.step_dt
    credited_delta = torch.minimum(delta, commanded_delta)
    return credited_delta / (total_distance * env.step_dt) * ~cmd.flat


def stone_overspeed(env, command_name="base_velocity", allowance=0.05):
    """惩罚桩组正向速度明显超过当前低速指令，降低冲刺撞地概率。"""
    cmd = env.command_manager.get_term(command_name)
    actual = cmd.robot.data.root_lin_vel_b[:, 0]
    return overspeed_excess(cmd.vel_command_b[:, 0], actual, cmd.flat, allowance)


def stone_backward_motion(env, command_name="base_velocity", allowance=0.05):
    """梅花桩正向任务中惩罚明显反向运动，避免倒退离开起点平台。"""
    cmd = env.command_manager.get_term(command_name)
    actual = cmd.robot.data.root_lin_vel_b[:, 0]
    return backward_speed_excess(actual, cmd.flat, allowance)


def stone_lateral_motion(env, command_name="base_velocity"):
    """桩组只给 +x 指令，惩罚机身系横向漂移以保留车道与足端目标。"""
    cmd = env.command_manager.get_term(command_name)
    lateral = cmd.robot.data.root_lin_vel_b[:, 1]
    return lateral_speed_penalty(lateral, cmd.flat)


def stone_lane_deviation(env, command_name="base_velocity"):
    """对离开中线后的持续偏移提供二次惩罚，远处仍保留恢复梯度。"""
    cmd = env.command_manager.get_term(command_name)
    lateral_position = cmd.robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    return lane_deviation_penalty(lateral_position, cmd.flat)


def base_contact_recovery(env, sensor_cfg, threshold=1.0, grace_s=0.50,
                          upright_threshold=0.50):
    """直立时允许全路线短暂恢复 base 擦碰，倒伏立即终止，持续压底超时终止。"""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids]
    force = torch.linalg.vector_norm(force, dim=-1).amax(dim=1)
    data = env.scene["robot"].data
    upright = -data.projected_gravity_b[:, 2]
    command = env.command_manager.get_term("base_velocity")
    touching = (force > threshold) & ~command.flat
    state = getattr(env, "_dog_w1_base_contact_termination", None)
    if state is None:
        state = {
            "elapsed": torch.zeros(env.num_envs, device=force.device),
            "failed": torch.zeros(env.num_envs, device=force.device, dtype=torch.bool),
            "step": -1,
        }
        env._dog_w1_base_contact_termination = state
    if state["step"] != env.common_step_counter:
        reset = env.episode_length_buf == 0
        elapsed = torch.where(reset, torch.zeros_like(state["elapsed"]), state["elapsed"])
        failed = state["failed"] & ~reset
        elapsed = torch.where(touching, elapsed + env.step_dt, torch.zeros_like(elapsed))
        failed |= base_contact_grace_failed(
            touching, upright > upright_threshold, elapsed, grace_s,
        )
        state["elapsed"] = elapsed
        state["failed"] = failed
        state["step"] = env.common_step_counter
    return state["failed"]


def base_contact_penalty(env, sensor_cfg, threshold=1.0, grace_s=0.50):
    """任何位置 base 持续触碰都会受到一次性扣分，终止项独立判断是否倒伏。"""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids]
    touching = torch.linalg.vector_norm(force, dim=-1).amax(dim=1) > threshold
    command = env.command_manager.get_term("base_velocity")
    state = getattr(env, "_dog_w1_base_contact_penalty", None)
    if state is None:
        state = {"elapsed": torch.zeros(env.num_envs, device=force.device),
                 "emitted": torch.zeros(env.num_envs, device=force.device, dtype=torch.bool), "step": -1}
        env._dog_w1_base_contact_penalty = state
    if state["step"] != env.common_step_counter:
        reset = env.episode_length_buf == 0
        elapsed = torch.where(reset, torch.zeros_like(state["elapsed"]), state["elapsed"])
        state["emitted"] &= ~reset
        elapsed = torch.where(touching & ~command.flat, elapsed + env.step_dt, torch.zeros_like(elapsed))
        state["elapsed"] = elapsed
        state["step"] = env.common_step_counter
    expired = touching & (state["elapsed"] >= grace_s) & ~command.flat
    event = expired & ~state["emitted"]
    state["emitted"] |= expired
    return event.float() / env.step_dt




def lane_keeping(env, lane_y=0.0, lane_std=0.20, heading_std=0.25):
    """保持路线中心线；航向误差复用路线命令的目标方向。"""
    data = env.scene["robot"].data
    y = data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    cmd = env.command_manager.get_term("base_velocity")
    delta = cmd.target_delta()
    target_heading = torch.atan2(delta[:, 1], delta[:, 0])
    heading_error = torch.atan2((target_heading - data.heading_w).sin(),
                                (target_heading - data.heading_w).cos())
    reward = torch.exp(-((y - lane_y) / lane_std).square() - (heading_error / heading_std).square())
    return reward * ~cmd.flat


def stone_stall(env, command_name="base_velocity", window_s=2.0, min_progress=0.05, goal_zone_x=END_X - 0.4):
    """前进受阻时每个观察窗口只处罚一次，终点减速区不处罚。"""
    cmd = env.command_manager.get_term(command_name)
    x = cmd.robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    state = getattr(env, "_dog_w1_stall_state", None)
    if state is None:
        state = {"start_x": x.clone(), "elapsed": torch.zeros_like(x), "step": -1}
        env._dog_w1_stall_state = state
    if state["step"] != env.common_step_counter:
        reset = env.episode_length_buf == 0
        state["start_x"] = torch.where(reset, x, state["start_x"])
        state["elapsed"] = torch.where(reset, torch.zeros_like(x), state["elapsed"])
        state["elapsed"] += env.step_dt
        window_done = state["elapsed"] >= window_s
        stalled = (x - state["start_x"] < min_progress) & (cmd.vel_command_b[:, 0] > 0.05) & (x < goal_zone_x)
        state["event"] = window_done & stalled
        state["start_x"] = torch.where(window_done, x, state["start_x"])
        state["elapsed"] = torch.where(window_done, torch.zeros_like(x), state["elapsed"])
        state["step"] = env.common_step_counter
    return state["event"].float() / env.step_dt * ~cmd.flat
