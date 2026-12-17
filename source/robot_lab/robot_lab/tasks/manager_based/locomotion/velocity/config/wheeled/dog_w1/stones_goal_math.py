"""梅花桩终点判定与密集引导的纯张量计算。"""

import torch


def front_support_correction(height_error, vertical_speed, lift):
    """支撑前轮意外离地时给出向下的附加力（N）。高度误差单位 m，向上为正。"""
    # 2 mm 死区，至 6 mm 平滑介入。回落时减力，计划摆动时完全退出。
    blend = ((height_error - .002) / .004).clamp(0., 1.)
    force = (1000. * (height_error - .003 + .006 * vertical_speed)).clamp(0., 35.)
    return torch.where(lift == 0., force * blend, 0.)


def split_lane_foothold_targets(stone_xy, approach_offset=0.05, edge_offset=0.04):
    """返回同侧前足、后足的桩目标，沿前进方向分别预留前后半区。"""
    front_left = stone_xy[0::2].clone()
    front_right = stone_xy[1::2].clone()
    rear_left = front_left.clone()
    rear_right = front_right.clone()
    front_left[:, 0] += edge_offset - approach_offset
    front_right[:, 0] += edge_offset - approach_offset
    rear_left[:, 0] -= edge_offset + approach_offset
    rear_right[:, 0] -= edge_offset + approach_offset
    return front_left, front_right, rear_left, rear_right


def ordered_foothold_eligibility(index, lengths):
    """前后轮依次踩相邻桩，单步只释放一条腿且至少三轮保持支撑。"""
    fl, fr, rl, rr = index.unbind(dim=1)
    allowed = torch.zeros_like(index, dtype=torch.bool)
    # 坐标约定 y>0 为左侧，因此 FL/RL 走 S1、S3、S5，FR/RR 走 S2、S4、S6。
    # 前足先踩每个桩，同侧后足紧接着复踩。每步只摆动一条腿，留下三轮支撑。
    stages = [
        ((0, 0, 1, 1), 0),  # FL -> S1
        ((1, 0, 1, 1), 2),  # RL 离开起点平台锚点
        ((1, 0, 2, 1), 2),  # RL 复踩 S1
        ((1, 0, 3, 1), 1),  # FR -> S2
        ((1, 1, 3, 1), 3),  # RR 第一个平台中间点
        ((1, 1, 3, 2), 3),  # RR 第二个平台中间点
        ((1, 1, 3, 3), 3),  # RR 复踩 S2
        ((1, 1, 3, 4), 0),  # FL -> S3
        ((2, 1, 3, 4), 2),  # RL -> S3
        ((2, 1, 4, 4), 1),  # FR -> S4
        ((2, 2, 4, 4), 3),  # RR -> S4
        ((2, 2, 4, 5), 0),  # FL -> S5
        ((3, 2, 4, 5), 2),  # RL -> S5
        ((3, 2, 5, 5), 1),  # FR -> S6
        ((3, 3, 5, 5), 3),  # RR -> S6
        ((3, 3, 5, 6), 0),  # FL -> 终点平台
        ((4, 3, 5, 6), 2),  # RL -> 终点平台
        ((4, 3, 6, 6), 1),  # FR -> 终点平台
        ((4, 4, 6, 6), 3),  # RR -> 终点平台
    ]
    for state, foot in stages:
        match = (index == torch.tensor(state, device=index.device)[None, :]).all(dim=1)
        allowed[:, foot] |= match
    # 路线结束后四轮各自登上终点平台，沿用四轮顺序。
    # 主状态序列已显式覆盖各自终点目标，不额外开放并行终点阶段。
    return allowed & (index < lengths[None, :])


def initial_stance_valid(contact, wheel_xy, wheel_z, platform_size, platform_top_z,
                         wheel_radius, height_tolerance=0.05):
    """结合接触传感器和几何覆盖判断 reset 时的有效支撑轮。"""
    inside = wheel_xy.abs().amax(dim=-1) <= platform_size / 2 + wheel_radius
    on_top = (wheel_z - platform_top_z).abs() <= height_tolerance
    return contact & inside & on_top


def foothold_target_reached(target_error, tolerance):
    """仅当轮心进入计划落点容差范围时推进足端序号。"""
    return target_error <= tolerance


def advance_swing_phase(swing_time, eligible, step_dt, swing_duration):
    """计划腿获准后主动推进摆动轨迹，不能等待接触消失才开始摆动。"""
    updated = swing_time + eligible.to(swing_time.dtype) * step_dt
    return updated.clamp(max=swing_duration)


def damped_ik_joint_delta(jacobian, position_error, damping=0.12, max_step=0.08):
    """把足端位置误差转换为限幅的阻尼最小二乘关节角修正。"""
    identity = torch.eye(3, device=jacobian.device, dtype=jacobian.dtype)
    gram = jacobian @ jacobian.transpose(-1, -2) + damping**2 * identity
    task_step = torch.linalg.solve(gram, position_error.unsqueeze(-1))
    joint_step = (jacobian.transpose(-1, -2) @ task_step).squeeze(-1)
    return joint_step.clamp(-max_step, max_step)


def base_contact_grace_failed(touching, recovery_pose, elapsed, grace_s):
    """机身在恢复姿态允许短暂触碰，超时或恢复姿态外立即失败。"""
    return touching & (~recovery_pose | (elapsed >= grace_s))


def goal_valid(env_xy, wheel_xy, contacts, linear_velocity, angular_velocity,
               projected_gravity_z, end_x, platform_size):
    """返回满足终点位置、四轮支撑、低速及直立条件的环境掩码。"""
    base_in_goal = (env_xy[:, 0] - end_x).abs() <= 0.18
    margin = 0.025
    wheels_in_goal = (
        (wheel_xy[..., 0] >= end_x - platform_size / 2 + margin)
        & (wheel_xy[..., 0] <= end_x + platform_size / 2 - margin)
        & (wheel_xy[..., 1].abs() <= platform_size / 2 - margin)
    ).all(dim=1)
    stable = torch.linalg.vector_norm(linear_velocity, dim=1) < 0.18
    stable &= torch.linalg.vector_norm(angular_velocity, dim=1) < 0.20
    stable &= projected_gravity_z < -0.90
    return base_in_goal & wheels_in_goal & contacts.all(dim=1) & stable


def goal_approach_score(env_xy, wheel_xy, contacts, projected_gravity_b,
                        linear_velocity, angular_velocity, end_x, platform_size):
    """平滑计算终点接近、落轮覆盖、接触和稳定程度，输出 [0, 1] 分数。"""
    x, y = env_xy.unbind(dim=1)
    near_goal = ((x - (end_x - 0.85)) / 0.85).clamp(0.0, 1.0)
    base_alignment = torch.exp(-((x - end_x) / 0.35).square() - (y / 0.35).square())
    margin = 0.025
    in_goal = (
        (wheel_xy[..., 0] >= end_x - platform_size / 2 + margin)
        & (wheel_xy[..., 0] <= end_x + platform_size / 2 - margin)
        & (wheel_xy[..., 1].abs() <= platform_size / 2 - margin)
    )
    wheel_support = 0.5 * in_goal.float().mean(dim=1) + 0.5 * contacts.float().mean(dim=1)
    upright = ((-projected_gravity_b[:, 2] - 0.65) / 0.35).clamp(0.0, 1.0)
    linear_speed = torch.linalg.vector_norm(linear_velocity, dim=1)
    angular_speed = torch.linalg.vector_norm(angular_velocity, dim=1)
    stability = torch.exp(-linear_speed.square() / (2 * 0.25 ** 2)
                          - angular_speed.square() / (2 * 0.35 ** 2))
    score = 0.45 * base_alignment + 0.40 * wheel_support + 0.15 * upright
    return score * (0.5 + 0.5 * stability) * near_goal


def overspeed_excess(commanded_forward_speed, actual_forward_speed, flat, allowance=0.05):
    """返回桩组正向速度超过指令容差后的平方超速量。"""
    excess = (actual_forward_speed - commanded_forward_speed - allowance).clamp_min(0.0)
    return excess.square() * ~flat


def backward_speed_excess(actual_forward_speed, flat, allowance=0.05):
    """返回桩组收到正向指令时的反向速度平方惩罚。"""
    excess = (-actual_forward_speed - allowance).clamp_min(0.0)
    return excess.square() * ~flat


def lateral_speed_penalty(actual_lateral_speed, flat):
    """桩组只允许沿 +x 前进时，对实际机身横向速度提供平滑平方惩罚。"""
    return actual_lateral_speed.square() * ~flat


def lane_deviation_penalty(actual_lateral_position, flat):
    """对桩组机身相对路线中线的横向偏差保留持续梯度。"""
    return actual_lateral_position.square() * ~flat


def advance_goal_hold(valid, hold_steps, finished, step_dt, required_duration=0.30):
    """更新稳定保持时长，并只在首次满足时发出成功事件。"""
    hold_steps = torch.where(valid, hold_steps + step_dt, torch.zeros_like(hold_steps))
    event = (hold_steps >= required_duration) & ~finished
    return hold_steps, event, finished | event


