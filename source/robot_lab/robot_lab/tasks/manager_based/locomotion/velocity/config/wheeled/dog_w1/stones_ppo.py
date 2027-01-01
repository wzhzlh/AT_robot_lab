"""普通 Stones 的单步目标 PPO 任务，复用 Flat 本体状态与电机接口。"""

import torch
from isaaclab import sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from .commands import DogW1FlatVelocityCommand
from .flat_env_cfg import ATDogDogW1FlatEnvCfg
from .rewards import standing_joint_velocity, standing_posture
from .stones_rewards import FlatPhaseContact
from .stones_layout import HEIGHT, PLATFORM_SIZE, START_X
from .stones_balance import balance_cost, landing_bonus, update_coverage, support_margin

# 三组固定尺寸碰撞体按课程选择，未启用的盒体移到地面以下。
SIZES = (PLATFORM_SIZE, PLATFORM_SIZE) + (.29,) * 2 + (.26,) * 4 + (.20,) * 8
WHEELS = [leg + "_foot" for leg in ("FL", "FR", "RL", "RR")]


class StonesCommand(DogW1FlatVelocityCommand):

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, device = self.num_envs, self.device
        self.rows = torch.arange(n, device=device)
        self.flat = self.rows >= round(.65 * n)
        print(f"[Stones] obstacles={round(.65*n)} flat={n-round(.65*n)}")
        self.feet = self.robot.find_bodies(WHEELS, preserve_order=True)[0]
        self.box = torch.zeros(n, len(SIZES), 5, device=device)
        self.box[:, :, 2] = torch.tensor(SIZES, device=device)
        self.thigh_ids, self.calf_ids = [
            self.robot.find_joints([name.replace("foot", joint) for name in WHEELS], preserve_order=True)[0]
            for joint in ("thigh_joint", "calf_joint")
        ]
        self.target = torch.zeros(n, 8, device=device)
        self.hold = torch.zeros_like(self.rows)
        self.max_hold = torch.zeros_like(self.rows)
        self.bottom = torch.zeros_like(self.flat)
        self.visited = torch.zeros(n, 4, len(SIZES), device=device, dtype=torch.bool)
        self.support_frames = torch.zeros_like(self.visited, dtype=torch.int32)
        self.supported = torch.zeros_like(self.visited)
        self.best = torch.zeros(n, device=device)
        self.distance = self.best.clone()
        self.shaping = self.best.clone()
        self.best_lift = self.best.clone()
        self.reward_air = torch.zeros_like(self.flat)
        self.reward_stable = torch.zeros_like(self.rows)
        self.stall = self.best.clone()
        self.anchor = self.best.clone()
        self.speed = self.best.clone()
        self.level = env.cfg.stones_level
        self.evaluating = False
        self.first_hit = torch.zeros_like(self.flat)
        self.ended = torch.zeros_like(self.flat)
        self.group_level = torch.full_like(self.rows, -2)
        self.recent = torch.zeros(3, device=device)
        self.windows = 0
        self.standard_envs = 0
        self.mid_envs = 0
        self.metrics["mid_start"] = self.best.clone()
        self.metrics["target_active"] = self.best.clone()
        self.metrics["end_wheels"] = self.best.clone()
        self.metrics["stone_wheels"] = self.best.clone()
        self.metrics["peak_x"] = self.best.clone()
        self.metrics["target_hits"] = self.best.clone()
        self.metrics["crossed"] = self.best.clone()

    def reset(self, env_ids=None):
        ids = self.rows if env_ids is None else env_ids
        # 只统计本级已完成的障碍回合，避免把平地回合和初始化计入通过率。
        eligible = ~self.flat[ids] & (self.group_level[ids] == self.level)
        passed = self.hold >= 25
        self.recent += torch.stack((eligible.sum(), (eligible & passed[ids] & ~self.bottom[ids]).sum(),
                                    (eligible & self.bottom[ids]).sum()))
        if not self.evaluating and self.recent[0].item() >= 200:
            n, passed, missed = self.recent.tolist()
            self.windows = self.windows + 1 if passed/n >= .90 and missed/n <= .05 else 0
            print(f"[Stones] level={self.level} episodes={n:.0f} success={passed/n:.3f} floor={missed/n:.3f}", flush=True)
            self.recent.zero_()
        self.group_level[ids] = self.level
        self.bottom[ids] = self.first_hit[ids] = self.ended[ids] = False
        stats = super().reset(ids)
        self.plan.reset(ids)
        self.target[ids] = 0.
        self.visited[ids] = self.supported[ids] = False
        self.support_frames[ids] = 0
        self.best[ids] = self.stall[ids] = self.hold[ids] = 0
        self.max_hold[ids] = 0
        self.distance[ids] = torch.inf
        self.shaping[ids] = 0.
        self.best_lift[ids] = 0.
        self.reward_air[ids] = False
        self.reward_stable[ids] = 0
        self._layout(ids)
        return stats

    def _mid_start(self, ids):
        # 仅从本轮仍在运行的标准起台环境复制状态，避免从中段起步样本递归复制。
        limit = self.standard_envs - self.mid_envs
        dst = ids[(ids >= limit) & (ids < self.standard_envs)]
        if not len(dst):
            return
        data, origins = self.robot.data, self._env.scene.env_origins
        x = data.root_pos_w[:, 0] - origins[:, 0]
        viable = (self.rows < limit) & (x > .88) & ~self.ended & (self.loaded().sum(1) >= 2)
        viable &= (self.plan.index >= 11) & (self.plan.index <= 15) & self.loaded().all(1)
        viable &= self.covered.all(1) & (self.stall < .4)
        viable[ids] = False
        # 目标进度分散于当前策略能达到的中后段，左右布局严格匹配。
        side = self.box[:, 8, 1]
        valid = viable[None] & (side[dst, None] == side[None])
        aim = 1.0 + torch.rand(len(dst), 1, device=self.device) * 1.5
        aim = 2.12 + .58 * torch.rand_like(aim)
        cost = (aim - x[None]).abs().masked_fill(~valid, torch.inf)
        value, src = cost.min(1)
        dst, src = dst[value.isfinite()], src[value.isfinite()]
        if not len(dst):
            return
        state = data.root_state_w[src].clone()
        state[:, :3] += origins[dst] - origins[src]
        self.robot.write_root_state_to_sim(state, env_ids=dst)
        self.robot.write_joint_state_to_sim(data.joint_pos[src], data.joint_vel[src], env_ids=dst)
        for obj, fields in (
            (self.plan, ("active", "point", "leg")),
            (self, ("target", "visited", "supported", "support_frames", "best", "anchor",
                    "distance", "shaping", "best_lift")),
        ):
            for name in fields:
                buf = getattr(obj, name)
                buf[dst] = buf[src]
        # 桩宽、规划器和奖励去重状态跟随同一条真实轨迹。
        for name in ("index", "settled", "swing_frames"):
            buf = getattr(self.plan, name)
            buf[dst] = buf[src]
        for name in ("covered", "previous_top", "roll_best", "swing_best", "touch_best", "clear_best",
                     "balance_best", "steady_best", "first_hit",
                     "end_hold_best", "max_hold", "hold", "reward_air", "reward_stable"):
            buf = getattr(self, name)
            buf[dst] = buf[src]
        self.box[dst, 8:14, 2] = self.box[src, 8:14, 2]
        self.metrics["mid_start"][dst] = 1.

    def _update_command(self):
        super()._update_command()
        data = self.robot.data
        pos = data.root_pos_w - self._env.scene.env_origins
        yaw = data.heading_w
        if hasattr(self, "lidar_pose"):
            self.sample_lidar()
            pos, yaw = self.lidar_pose[:, :3], self.lidar_pose[:, 3]
        # 固定六桩的任务目标和换步只依赖里程，不读取 2 N 接触力或踩桩确认。
        gate_pos = pos.clone()
        if hasattr(self, "travel"):
            gate_pos[:, 0] = self.travel
            # 新起台中心在首步预告线之后，先等待初始落地，再发首步指令。
            self.plan.enabled = ~self.flat & (self.travel >= START_X)
        confirmed = self.plan.confirm(gate_pos)
        self.target = self.plan.select(pos, yaw)
        self.reward_air = self.reward_air & self.plan.active & ~confirmed
        self.reward_stable = torch.where(self.plan.active & ~confirmed, self.reward_stable, 0)
        exit_x = self.box[:, 1, 0] - self.box[:, 1, 2] / 2
        self.metrics["target_active"] += self.plan.active.float() / self._env.max_episode_length
        self.distance = torch.where(self.plan.active & ~confirmed, self.distance, torch.inf)
        self.shaping = torch.where(self.plan.active & ~confirmed, self.shaping, 0.)
        self.best_lift = torch.where(self.plan.active & ~confirmed, self.best_lift, 0.)
        self.vel_command_b[~self.flat] = 0.
        self.vel_command_b[:, 0] = torch.where(self.flat, self.vel_command_b[:, 0],
            torch.where(pos[:, 0] > exit_x + .45, 0., self.speed))
        # 最后一轮接替时逐步减速，保留小幅前进量直到完成换步。
        approach = (self.plan.index >= 15) & ~self.flat
        limit = ((exit_x + .45 - pos[:, 0]) * .9).clamp_min(.08)
        stop = (self.plan.index >= 16) & (pos[:, 0] >= exit_x + .30)
        vx = self.vel_command_b[:, 0]
        vx.copy_(torch.where(approach, torch.where(stop, 0., vx.minimum(limit)), vx))


def command(env):
    return env.command_manager.get_term("base_velocity")


def single_target(env):
    return command(env).target


def wheel_positions(env):
    cmd = command(env)
    return cmd.robot.data.body_pos_w[:, cmd.feet] - env.scene.env_origins[:, None]


def failed(env):
    cmd = command(env)
    cmd.bottom = ~cmd.flat & (wheel_positions(env)[:, :, 2].amin(1) < .095)
    cmd.ended = cmd.bottom | (~cmd.flat & (cmd.stall > 4.))
    # 机身过低与已有的倾角、轮端触底判据共同替代机身碰撞力终止。
    base_z = cmd.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    cmd.ended |= base_z < .14 + HEIGHT * (~cmd.flat)
    return cmd.ended


def first_step(env):
    cmd = command(env)
    return (cmd.group_level == -1) & cmd.first_hit


def crossed(env):
    cmd = command(env)
    data = cmd.robot.data
    on_end = (wheel_positions(env)[:, :, :2] - cmd.box[:, 1:2, :2]).abs().amax((1, 2)) < cmd.box[:, 1, 2] / 2 - .03
    stable = on_end & cmd.loaded().all(1) & (data.root_lin_vel_b.norm(dim=1) < .1)
    stable &= (data.projected_gravity_b[:, 2] < -.95) & ~cmd.flat
    cmd.hold = torch.where(stable, cmd.hold + 1, 0)
    return cmd.hold >= 25


def step_reward(env):
    cmd = command(env)
    plan, rows = cmd.plan, cmd.rows
    feet, contact = wheel_positions(env), cmd.loaded()
    wheel = feet[rows, plan.leg]
    error = wheel - plan.point
    error[:, 2] -= .0765
    dist = error.norm(dim=1)
    swinging = plan.active & ~contact[rows, plan.leg]
    # 贴地滚动也更新距离基准，只奖励离地后新增的接近量。
    cmd.distance = torch.where(plan.active & ~swinging, cmd.distance.minimum(dist), cmd.distance)
    cmd.distance = torch.where(cmd.distance.isinf() & plan.active, dist, cmd.distance)
    delta = torch.where(swinging, (cmd.distance - dist).clamp_min(0.), 0.)
    delta = torch.minimum(delta, (.25 - cmd.shaping).clamp_min(0.))
    cmd.shaping += delta
    cmd.distance -= delta
    # 只有指定轮真正稳定落在目标所属实体的顶面才计分，按轮和实体去重。
    half = cmd.box[:, :, 2] / 2
    margin = half - (wheel[:, None, :2] - cmd.box[:, :, :2]).abs().amax(2)
    inside = (plan.point[:, None, :2] - cmd.box[:, :, :2]).abs().amax(2) < half
    top = (wheel[:, 2:3] - .0765 - cmd.box[:, :, 4]).abs() < .015
    inside[:, 0] = False
    # 后轮参考点离后沿 2.2 cm，原 2.5 cm 门槛会拒绝图纸落点。
    edge_margin = .02 if hasattr(cmd, "centers") else .025
    hit = inside & top & (margin > edge_margin) & ~cmd.visited[rows, plan.leg]
    # 经过桩间空隙不等于抬轮，指定轮必须实际高出正常轮心高度 2 cm。
    cmd.reward_air |= plan.active & (wheel[:, 2] > HEIGHT + .0765 + .02)
    cmd.reward_stable = torch.where(plan.active & cmd.reward_air & contact[rows, plan.leg],
                                    cmd.reward_stable + 1, 0)
    air, stable = cmd.reward_air, cmd.reward_stable
    hit &= (plan.active & air & (stable >= 2) & contact[rows, plan.leg])[:, None]
    cmd.visited[rows, plan.leg] |= hit
    event = hit.any(1).float()
    cmd.first_hit |= hit[:, 2:].any(1) & (contact.sum(1) >= 3) & ~cmd.bottom
    cmd.metrics["target_hits"] += event
    x = cmd.robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    # 已进入终台停车区后前冲无收益。速度超过指令时限制每拍可计的距离。
    progress = (x.minimum(cmd.box[:, 1, 0] - .12) - cmd.best).clamp_min(0.)
    progress = torch.minimum(progress, (cmd.speed + .10) * env.step_dt)
    cmd.best = cmd.best.maximum(x)
    cmd.metrics["peak_x"] = torch.where(cmd.flat, 0., cmd.best)
    # 只有累计推进四厘米或实际落在新支撑面才清空停滞计时。
    improved = (cmd.best - cmd.anchor >= .04) | hit.any(1) | cmd.flat
    cmd.anchor = torch.where(improved, cmd.best, cmd.anchor)
    cmd.stall = torch.where(improved, 0., cmd.stall + env.step_dt)
    extra = (~contact & ~cmd.target[:, :4].bool()).sum(1)
    success = cmd.hold == 25
    success &= cmd.covered.all(1) & ~cmd.ended & ~env.termination_manager.time_outs
    value = torch.zeros_like(delta)
    # 初始课程中降低立即跌落与拖延跌落之间的折扣收益差。
    fall = env.termination_manager.get_term("bad_orientation")
    penalty = torch.where((cmd.group_level == 0) & (cmd.bottom | fall), 9., 20.)
    success &= ~fall
    cmd.metrics["full_course"] += success.float()
    cmd.metrics["crossed"] += success.float()
    value += 60.*success.float() - penalty*(cmd.ended | fall).float()
    # 首步课程只强化指定前轮，不能把单轮落脚算成整段通过。
    value += 8. * ((cmd.group_level == -1) & hit[:, 2:].any(1) & cmd.first_hit).float()
    # 支撑轮靠近边缘时降低继续滚动的收益。
    clearance = half[:, None, :] - (feet[:, :, None, :2] - cmd.box[:, None, :, :2]).abs().amax(3)
    clearance = clearance.masked_fill(cmd.box[:, None, :, 4] < 0, -torch.inf)
    # 连续贴地且在实体安全区才算接替。计划命中仍独立计分，其他轮只能获得较小的首次支撑奖励。
    surface = (feet[:, :, None, 2] - .0765 - cmd.box[:, None, :, 4]).abs() < .015
    on_box = surface & contact[:, :, None] & (clearance > edge_margin)
    cmd.support_frames = torch.where(on_box, cmd.support_frames + 1, 0)
    new_support = (cmd.support_frames == 3) & ~cmd.supported
    # 同一根桩的首次有效支撑只奖励一次，后轮接替仍有逐轮奖励。
    new_stone = new_support[:, :, 8:14].any(1) & ~cmd.supported[:, :, 8:14].any(1)
    top_contact = (contact[:, :, None] & (clearance[:, :, 8:14] > 0.)
                   & ((feet[:, :, None, 2] - .0765 - cmd.box[:, None, 8:14, 4]).abs() < .02))
    cmd.covered = update_coverage(cmd.previous_top, cmd.covered, top_contact)
    cmd.previous_top = top_contact
    cmd.metrics["covered_count"] = cmd.covered.sum(1).float()
    grounded = on_box.any(2).sum(1)
    # 摆动要求另三轮在实体顶面贴地。安全余量仅用于落脚加分。
    stance = top_contact.any(2) | (contact & surface[:, :, :2].logical_and(clearance[:, :, :2] > 0.).any(2))
    requested = cmd.target[:, :4].bool()
    tripod = (stance | requested).all(1)
    valid_support = tripod & ~cmd.ended & ~fall
    raised = ~contact & (feet[:, :, 2] > .2965)
    moving = ~cmd.flat & (x > START_X + .08) & (x < 2.95)
    violation = moving & raised.any(1) & (~tripod | (raised & ~requested).any(1))
    value += 2*delta * valid_support
    # 所有步共用里程参考。滚动和摆动误差只参与打分，不给策略喂仿真轮心。
    idx = plan.index.clamp_max(len(plan.order)-1)
    active = plan.active & valid_support
    px, dz = plan.reference(x)
    roll_error = (feet[:, :, 0] - px).abs()
    roll_cost = (roll_error * ~requested).sum(1)
    arc_error = (error[:, 2] - dz[rows, plan.leg]).abs()
    cost = 16.*roll_cost + plan.active*(22.*roll_error[rows, plan.leg] + 32.*arc_error)
    value -= env.step_dt * moving * (cost + 68.*violation + 35.*(raised.sum(1) > 1))
    value -= env.step_dt * plan.active * (32.*~tripod + 24.*(error[:, 2] < -.012))
    # 后轮先沿支撑面滚到起摆点。以最高进度计分，来回滚动不能重复获得收益。
    approach = (wheel[:, 0] - plan.knots[idx, 2] + .35).clamp(0., .35)
    rolling = active & (plan.leg >= 2) & stance[rows, plan.leg]
    roll_gain = (approach - cmd.roll_best[rows, idx]).clamp_min(0.) * rolling
    cmd.roll_best[rows, idx] += roll_gain
    value += 54.*roll_gain
    # 后轮接替时先惩罚前轮连续倒退，防止等到失载才收到反馈。
    rear_turn = plan.active & (plan.leg >= 2) & ~cmd.flat
    backward = (-cmd.robot.data.body_lin_vel_w[:, cmd.feet[:2], 0] - .04).clamp(0., 1.)
    lag = (px[:, :2] - feet[:, :2, 0] - .035).clamp(0., .13)
    value -= env.step_dt * rear_turn * (22.*backward.sum(1) + 140.*lag.sum(1)
                                           + 55.*(~stance[:, :2]).sum(1))
    # 只给指定腿在三轮支撑下新增的接近、抬升与连续落稳计分。
    reach = (.58 - error[:, :2].norm(dim=1)).clamp_min(0.)
    height = ((error[:, 2] + .01)/.045).clamp(0., 1.)
    swing_gain = (reach*height - cmd.swing_best[rows, idx]).clamp_min(0.) * active * swinging
    cmd.swing_best[rows, idx] += swing_gain
    # 跨越间隙时保留净空，接近落点时要求平稳下降，不能靠停在目标正上方刷分。
    radius = error[:, :2].norm(dim=1)
    desired = .075*(radius/.14).clamp_max(1.)
    arc = (1. - (error[:, 2] - desired).abs()/.09).clamp_min(0.)
    clear_score = (error[:, 2]/.075).clamp(0., 1.)*.14 + arc*reach.square()/.58
    clear_gain = (clear_score - cmd.clear_best[rows, idx]).clamp_min(0.) * active * swinging
    cmd.clear_best[rows, idx] += clear_gain
    stable_frames = (cmd.support_frames[rows, plan.leg] * inside).amax(1).clamp_max(3)
    score = (stable_frames/3.) * (1. + (1. - dist/.10).clamp_min(0.))
    settle_gain = (score - cmd.touch_best[rows, idx]).clamp_min(0.) * active * air
    cmd.touch_best[rows, idx] += settle_gain
    steady = torch.minimum(cmd.support_frames.amax(2).amin(1), stable_frames)
    steady_gain = (steady - cmd.steady_best[rows, idx]).clamp_min(0.) * active * air
    cmd.steady_best[rows, idx] += steady_gain
    focus = idx == cmd.focus_step
    # 仅靠车轮滚过窄缝只能获得少量落地反馈。指定轮三轮支撑下净空达 2 cm 才给足落稳分。
    lift_credit = .1 + .9*(cmd.best_lift/.4).clamp(0., 1.)
    value += (1. + .5*focus)*(40.*swing_gain + 48.*clear_gain
                              + lift_credit*(30.*settle_gain + 7.*steady_gain))
    # 支撑轮不能随摆轮一起离开旧支点。只在起摆到落稳期间约束支撑轮超前滚动。
    ahead = (feet[:, :, 0] - px - .025).clamp(0., .12)
    value -= env.step_dt * plan.active * 180.*(ahead * ~requested).sum(1)
    base_xy = cmd.robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    margin_xy = support_margin(feet[:, :, :2], base_xy, cmd.stance_ids[plan.order[idx, 0]])
    balance = ((margin_xy + .10) / .13).clamp(0., 1.)
    gain = (balance - cmd.balance_best[rows, idx]).clamp_min(0.) * active
    cmd.balance_best[rows, idx] += gain
    value += 12.*gain - env.step_dt*swinging*24.*(1. - balance)
    if hasattr(cmd, "travel"):
        # 已有轨迹跟踪，策略重点优化三点支撑和抑制非指令轮离地。
        value -= 5.*violation + 2.*moving*raised.any(1)*(raised & ~requested).any(1)
    cmd.metrics["unsafe_swing_s"] += env.step_dt * violation
    value += valid_support * new_stone.float().sum(1) * 4.
    central = (clearance[:, :, 8:14] / half[:, None, 8:14]).clamp(0., 1.)
    landed = new_support[:, :, 8:14]
    if hasattr(cmd, "travel"):
        # 同桩交接必有纵向偏置，单独按横向桩心打分。首次稳定落脚奖励一次，持续支撑按时间扣分。
        dy = (feet[:, :, None, 1] - cmd.box[:, None, 8:14, 1]).abs()
        centered = torch.exp(-(dy / .030).square())
        value += 10. * valid_support * (landed * centered).sum((1, 2))
        value -= 6. * env.step_dt * (top_contact * (dy / .040).square()).sum((1, 2))
    y = cmd.robot.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    vy = cmd.robot.data.root_lin_vel_w[:, 1]
    bonus = landing_bonus(new_stone, landed, central, grounded, y) * valid_support
    mid = (x > .80) & (x < 2.65) & ~cmd.ended & ~cmd.flat
    cost = mid * env.step_dt * balance_cost(y, vy, feet[:, :, 2], grounded)
    value += bonus - cost
    cmd.metrics["balance_cost"] += cost
    cmd.metrics["landing_bonus"] += bonus
    cmd.metrics["rear_stones"] = (cmd.supported[:, 2:, 8:14] | landed[:, 2:]).any(1).sum(1).float()
    cmd.supported |= new_support
    full = (cmd.group_level >= 0) & ~cmd.ended
    # 终台四轮接替、减速、姿态稳定分别给出反馈，保持时间只奖励第一次达到的长度。
    on_end = on_box[:, :, 1]
    close = (cmd.box[:, 1, 0] - x).abs() < .35
    speed = cmd.robot.data.root_lin_vel_b[:, :2].norm(dim=1)
    roll_pitch = cmd.robot.data.projected_gravity_b[:, :2].square().sum(1)
    terminal_ready = (cmd.covered.all(1) & valid_support)
    value += terminal_ready * (new_support[:, :, 1].sum(1) * 4. + (cmd.hold > cmd.max_hold).float() * .3)
    # 上台后按最长连续四轮贴地计分，重落不能刷分。减速只在最后一轮也上台后学习。
    all_end = on_end.all(1) & terminal_ready
    frames = cmd.support_frames[:, :, 1].amin(1).clamp_max(25)
    added = (frames - cmd.end_hold_best).clamp_min(0.) * all_end
    cmd.end_hold_best += added
    value += 1.5*added + 1.2*terminal_ready*(cmd.hold > cmd.max_hold)
    value -= env.step_dt * all_end * 32.*(speed - .08).clamp_min(0.)
    cmd.max_hold = cmd.max_hold.maximum(cmd.hold)
    value -= full * env.step_dt * (12*roll_pitch + 8*(speed - cmd.speed - .14).clamp_min(0.))
    value -= full * env.step_dt * close * on_end.all(1) * (8*speed)
    cmd.metrics["end_wheels"] = cmd.supported[:, :, 1].float().sum(1)
    cmd.metrics["stone_wheels"] = cmd.supported[:, :, 2:].float().sum((1, 2))
    event = event * valid_support
    value += valid_support * 14*progress + 3*event
    # 速度跟踪和姿态分数会使策略在断边前等待，用时间成本抵消原地停留的收益。
    value -= full * env.step_dt * (2.5 + 3*(cmd.stall > .6).float())
    value -= full * env.step_dt * 5. * (cmd.stall > .45)
    # 只依据本次目标和轮端支撑判据打分，不合成轮速或指定关节轨迹。
    # 按本次摆动累计的新最短距离结算，防止反复抬落同一轮刷奖励。
    lift = (wheel[:, 2] - .2765).clamp(0., .05) / .05
    # 目标轮靠近桩边时主动卸载并抬高才有增益，每个目标只奖励一次最高净空。
    approaching = (error[:, 0] < -.035) & (error[:, 0] > -.60)
    raised = lift * swinging * approaching * valid_support
    gain = (raised - cmd.best_lift).clamp_min(0.)
    cmd.best_lift = cmd.best_lift.maximum(raised)
    value += valid_support * (delta * (6. + 10.*lift) + 2.5*gain)
    # 重视三轮支撑下第一次主动抬起及有净空的前摆，静止抬腿不能累计得分。
    value += valid_support * (9.*gain + 30.*delta*lift + 10.*event*cmd.best_lift)
    value += full * event * cmd.best_lift * 4.
    value -= full * env.step_dt * 7. * cmd.robot.data.root_lin_vel_b[:, 1].abs()

    # 非目标轮接近在用支撑面前缘时惩罚向外滚动。完全停在原地仍有停滞代价。
    outward = cmd.robot.data.body_lin_vel_w[:, cmd.feet, 0].clamp(0., 1.)
    forward_gap = cmd.box[:, None, :, 0] + half[:, None] - feet[:, :, None, 0]
    near_end = ((forward_gap < .06) & (forward_gap >= 0.) & surface
                & (feet[:, :, None, 1] - cmd.box[:, None, :, 1]).abs().lt(half[:, None])).any(2)
    supporting = near_end & contact & ~cmd.target[:, :4].bool()
    value -= full * env.step_dt * 12. * (supporting * outward).sum(1)
    # 支撑轮到窄桩前沿的最后 5 cm 逐步加大向外滚动代价，起台和平地不受影响。
    edge = (1. - forward_gap[:, :, 8:14] / .05).clamp(0., 1.)
    edge = (edge * surface[:, :, 8:14] * (forward_gap[:, :, 8:14] >= 0.)
            * ((feet[:, :, None, 1] - cmd.box[:, None, 8:14, 1]).abs() < half[:, None, 8:14])).amax(2)
    value -= full * env.step_dt * 40. * (supporting * outward * edge).sum(1)
    clearance = clearance.amax(2)
    risk = ((clearance < edge_margin) & contact).float().mean(1)
    value -= env.step_dt * 3. * risk
    value -= env.step_dt * (extra + 2*(cmd.stall > 1.5).float())
    return torch.where(cmd.flat, 0., value)


def flat_motion(env, command_name, asset_cfg, lateral_gait_threshold=None, yaw_threshold=.05):
    return command(env).flat * standing_joint_velocity(env, command_name, asset_cfg, lateral_gait_threshold, yaw_threshold)


def flat_posture(env, command_name, asset_cfg, lateral_gait_threshold=None, yaw_threshold=.05):
    return command(env).flat * standing_posture(env, command_name, asset_cfg, lateral_gait_threshold, yaw_threshold)


def support_height(env):
    cmd = command(env)
    z = cmd.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (z - torch.where(cmd.flat, .36, .56)).square()


@configclass
class StonesPPOEnvCfg(ATDogDogW1FlatEnvCfg):
    support_sizes = SIZES
    stones_level = -1
    stones_elevation_contract = {
        "target": ["FL", "FR", "RL", "RR", "x", "y", "z", "valid"],
    }
    phase_only_when_stepping = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.env_spacing = 10.
        self.episode_length_s = 30.
        for i, size in enumerate(self.support_sizes):
            setattr(self.scene, f"support_{i}", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Support_{i}",
                spawn=sim_utils.CuboidCfg(
                    size=(size, size, .20),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=100.),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., -1.9)),
            ))
        self.scene.contact_forces.history_length = self.decimation
        self.events.randomize_push_robot = None
        self.events.randomize_apply_external_force_torque = None
        cmd = self.commands.base_velocity
        cmd.class_type = StonesCommand
        cmd.debug_vis = False
        cmd.resampling_time_range = (31., 31.)
        self.observations.critic.single_target = ObservationTermCfg(func=single_target)
        self.rewards.base_height_l2 = RewardTermCfg(func=support_height, weight=-500.)
        self.rewards.feet_contact.func = FlatPhaseContact
        self.rewards.standing_joint_motion.func = flat_motion
        self.rewards.standing_joint_motion.weight = -8.
        self.rewards.standing_posture.func = flat_posture
        self.rewards.standing_posture.weight = -40.
        self.rewards.wheel_vel_variance.weight = 0.
        self.disable_zero_weight_rewards()
        for reward in vars(self.rewards).values():
            if isinstance(reward, RewardTermCfg):
                reward.weight *= .01
        self.rewards.single_step = RewardTermCfg(func=step_reward, weight=1/(self.sim.dt*self.decimation))
        self.terminations.first_step = TerminationTermCfg(func=first_step)
        self.terminations.crossed = TerminationTermCfg(func=crossed)
        self.terminations.missed = TerminationTermCfg(func=failed)
