"""持续建图和单步选点。选择器只读取地图、机身位姿和四轮承重信号。"""

import torch
from torch.nn import functional as F

from .stones_lidar import StonesLidar
from .stones_planner import StonesPlanner, CLEARANCE
from .stones_layout import STONE_XY, HEIGHT


class StaticLidar(StonesLidar):
    angle_noise = range_noise = 0.
    cell = .025

    def __init__(self, batch, device, dt, seed, boxes):
        super().__init__(batch, device, dt, seed, boxes)
        self.count = torch.zeros_like(self.z)
        self.axis = (torch.arange(self.width, device=device) - 48 + .5) * self.cell
        self.gap = torch.full((batch,), torch.inf, device=device)
        self.exit = self.gap.clone()
        self.surface = torch.zeros_like(self.gap)
        self._initialize_crop(device)

    def reset(self, ids):
        self.count[ids] = 0.
        self.surface[ids] = 0.
        self.gap[ids] = self.exit[ids] = torch.inf

    def _initialize_crop(self, device):
        axes = [(torch.arange(n, device=device) + .5) * self.cell + low
                for n, low in ((96, -.8), (64, -.8))]
        self.x, self.y = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)

    def _key(self, x, y):
        # 最后一格作为越界哨兵，禁止地图首尾环绕。
        i, j = (x / self.cell).floor().long() + 48, (y / self.cell).floor().long() + 128
        inside = (i >= 0) & (i < self.width) & (j >= 0) & (j < self.width)
        return torch.where(inside, i * self.width + j, self.width**2 - 1)

    def _merge(self, frame, seen):
        seen[:, -1] = False
        self.z = torch.where(seen, torch.where(self.count > 0, self.z.maximum(frame), frame), self.z)
        self.count += seen

    fixed_platforms = False

    def _platforms(self):
        # 只有中线下方确实有低处回波时才判为桩区。未知格不能证明存在空隙。
        # 干净回波下以上表面为基准，防止机身下蹲后把低处地面当支撑面。
        self.surface = self.z.masked_fill(self.count == 0, -torch.inf).amax(1)
        if self.fixed_platforms:
            return
        h = self.z.view(-1, self.width, self.width) - self.surface[:, None, None]
        seen = self.count.view_as(h) > 0
        low = (seen & (h < -.12))[:, :, 126:130].sum(2) >= 2
        high = seen & (h > -.035)
        wide = (high[:, :, 125:131].sum(2) >= 2) & high[:, :, 110:114].any(2) & high[:, :, 142:146].any(2)
        gap = torch.where(low & (self.axis > 0), self.axis, torch.inf).amin(1)
        self.gap = self.gap.minimum(gap)
        exit_row = wide & (self.axis > self.gap[:, None] + .25)
        self.exit = self.exit.minimum(torch.where(exit_row, self.axis, torch.inf).amin(1))

    def crop(self, base, quat, yaw):
        if self.tick % self.period == 0:
            self._scan(*self._pose(base, quat))
            self._platforms()
        self.tick += 1
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        keys = self._key(base[:, :1] + c*self.x - s*self.y, base[:, 1:2] + s*self.x + c*self.y)
        count = self.count.gather(1, keys).view(-1, 1, 96, 64)
        z = (self.z.gather(1, keys) - base[:, 2:3]).view_as(count)
        valid = count > 0
        # 保留真实未知掩码。上表面候选只允许邻域有足够回波支持的栅格。
        high = valid & (z + base[:, 2, None, None, None] > self.surface[:, None, None, None] - .035)
        support = high & (F.avg_pool2d(high.float(), 5, 1, 2) >= .68)
        edge = torch.zeros_like(z)
        for k in (3, 5, 7):
            edge += (F.avg_pool2d(high.float(), k, 1, k//2) >= .88).float()
            edge -= (F.max_pool2d(high.float(), k, 1, k//2) == 0).float()
        return torch.cat((z.masked_fill(~valid, 0.), valid.float(), (count / 3).clamp_max(1),
                          edge / 3), 1), support.flatten(1)


class SingleTarget:
    def __init__(self, n, device):
        self.rows = torch.arange(n, device=device)
        self.leg = torch.zeros_like(self.rows)
        self.point = torch.zeros(n, 3, device=device)
        self.last = torch.zeros(n, 4, device=device)
        self.active = self.leg.bool()
        self.air = self.leg.bool()
        self.stable = self.leg.clone()
        self.near_frames = self.leg.clone()
        self.side = torch.tensor([1., -1., 1., -1.], device=device)
        self.front = torch.tensor([True, True, False, False], device=device)
        self.codes = torch.eye(4, device=device)

    def reset(self, ids):
        self.last[ids] = 0
        self.active[ids] = self.air[ids] = False
        self.near_frames[ids] = self.stable[ids] = 0
        self.point[ids] = 0

    def select(self, lidar, grid, safe, pos, yaw, contact):
        # 在两侧分别搜索与中线断开的孤立桩面，前轮先行，后轮跟进同侧旧桩。
        x, y = lidar.x, lidar.y
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        wx = pos[:, :1] + c*x - s*y
        wy = pos[:, 1:2] + s*x + c*y
        island = (wx > lidar.gap[:, None] - .12) & (wx < lidar.exit[:, None] - .04)
        terminal = (wx > lidar.exit[:, None] + .07) & (wx < lidar.exit[:, None] + .18)
        candidates = safe & (island | terminal) & (grid[:, 3].flatten(1) >= .66)
        side = self.side
        same_lane = (wy[:, None] * side[None, :, None] - .20).abs() < .045
        ahead = wx[:, None] > self.last[:, :, None] + .285
        # 前轮在支撑面上向前滚动时，后轮可以提前获得该桩的后沿内侧目标。
        # 前轮尚未登桩时禁止后轮抢占。两侧前轮先完成首次落脚。
        front = self.front
        window = torch.where(front[:, None], (x > .11) & (x < .70), (x > -.36) & (x < .15))
        leader = self.last[:, [0, 1, 0, 1], None]
        ready = (self.last[:, :2] > 0).all(1)[:, None, None]
        follow = ready & (wx[:, None] <= leader + .09)
        ok = candidates[:, None] & same_lane & ahead & window & (front[None, :, None] | follow)
        score = wx[:, None] + 2*(wy[:, None].abs() - .20).abs() - .18 * grid[:, 3:4].flatten(2)
        cost, idx = score.masked_fill(~ok, torch.inf).min(2)
        best, leg = cost.min(1)
        # 接触检测允许一个轮短暂卸载，但必须确保选中轮当前承重。
        update = ~self.active & (contact.sum(1) >= 3) & contact[self.rows, leg] & best.isfinite()
        key = idx[self.rows, leg]
        point = torch.stack((wx[self.rows, key], wy[self.rows, key],
                             pos[:, 2] + grid[:, 0].flatten(1)[self.rows, key]), 1)
        self.point = torch.where(update[:, None], point, self.point)
        self.leg = torch.where(update, leg, self.leg)
        self.active |= update
        dx, dy, dz = (self.point - pos).unbind(1)
        local = torch.stack((c[:, 0]*dx+s[:, 0]*dy, c[:, 0]*dy-s[:, 0]*dx, dz), 1)
        return torch.cat((self.codes[self.leg], local, self.active[:, None]), 1) * self.active[:, None]

    def reach_error(self, pos, yaw, thigh, calf):
        # 默认站姿附近的一维线性近似，仅用于判断是否应该换步。
        offset = torch.where(self.front, .257, -.257) + .14 * (1.60 - self.side*(2*thigh + calf))
        dx, dy = (self.point - pos)[:, :2].unbind(1)
        return offset[self.rows, self.leg] - (dx*yaw.cos() + dy*yaw.sin())

    def confirm(self, contact, pos, released=None, error=None):
        loaded = contact[self.rows, self.leg]
        # 物理仿真 200 Hz、策略 50 Hz，两个控制周期之间也可能发生完整的卸载。
        if released is not None:
            transient = self.active & released[self.rows, self.leg]
            self.air |= transient
            self.stable.masked_fill_(transient, 0)
        self.air |= self.active & ~loaded
        self.stable = torch.where(loaded & self.air, self.stable + 1, 0)
        if error is not None:
            # 持续承重滚过窄缝也可换步。目标通常在桩心后约 4 cm。
            match = (error > -.04) & (error < .115)
            self.stable = torch.where(loaded & match & self.active,
                                      self.near_frames + 1, 0)
            self.near_frames = self.stable
            return self._finish(self.active & (self.stable >= 3))
        offset = self.point[:, 0] - pos[:, 0]
        match = (offset - torch.where(self.leg < 2, .235, -.235)).abs() < .18
        # 大步落地时前轮伸到机身前方约 0.45 m，额外等待两帧后允许该接触进入窗口。
        match |= (self.stable >= 5) & (self.leg < 2) & (offset > .40) & (offset < .475)
        # 3 帧确认接触后再给 5 帧进入机身相对窗口。过期必须重新离地，防止久停误切。
        done = self.active & match & (self.stable >= 3) & (self.stable <= 8)
        return self._finish(done)

    def _finish(self, done):
        self.near_frames.masked_fill_(done, 0)
        prev = self.last[self.rows, self.leg]
        self.last[self.rows, self.leg] = torch.where(done, self.point[:, 0], prev)
        self.active &= ~done
        self.air &= ~done & (self.stable < 8)
        return done


def six_positions(difficulty, side, offset_difficulty=None):
    """六桩连续课程。难度 1 精确恢复 0.30 米错位、0.60 米同侧间距及图纸终台。"""
    if offset_difficulty is None:
        offset_difficulty = difficulty
    first = .725 + .075*offset_difficulty
    pitch = .33 + .27*difficulty
    stagger = .065 + .235*offset_difficulty
    x = torch.stack([first + (i//2)*pitch + (i%2)*stagger for i in range(6)], 1)
    y = torch.stack([.20*side*((-1)**i) for i in range(6)], 1)
    return torch.stack((x, y), -1), x[:, -1] + first



def tail_positions(difficulty, side):
    """前三桩固定，第四至六桩及终台从短距逐渐恢复至标准位置。"""
    xy, _ = six_positions(torch.ones_like(difficulty), side)
    step = .17 + .13*difficulty
    for i in range(3, 6):
        xy[:, i, 0] = 1.4 + (i-2)*step
    return xy, xy[:, -1, 0] + .725 + .075*difficulty


# 起台中心为水平原点，z 为支撑顶面高度，单位为米。
FIXED_TOPS = tuple((x, y, HEIGHT) for x, y in STONE_XY)


class FixedTarget(SingleTarget):
    """按图纸顺序发布一个相对落点，继续使用承重与编码器确认换步。"""

    def __init__(self, n, device):
        super().__init__(n, device)
        # 只共享图纸和里程节点，不加载教师或生成关节标签。
        self.course = StonesPlanner(device)
        knots = self.course.knots.reshape(-1, 4)
        serial = knots[:, 0].argsort()
        self.knots = knots[serial]
        leg, lane_step = serial // 4, serial % 4
        self.order = torch.stack((leg, lane_step*2 + leg%2), 1)
        self.settled = torch.zeros_like(self.rows)
        self.swing_frames = torch.zeros_like(self.rows)
        self.points = torch.tensor(FIXED_TOPS, device=device)
        self.landings = torch.stack((self.knots[:, 3], self.side[leg]*.20,
                                     torch.full_like(self.knots[:, 3], HEIGHT)), 1)
        self.index = torch.zeros_like(self.rows)
        self.enabled = torch.ones_like(self.active)

    def reset(self, ids):
        super().reset(ids)
        self.index[ids] = self.settled[ids] = self.swing_frames[ids] = 0

    def confirm(self, contact, pos, released=None, error=None):
        # 落地和四轮支撑同时计时；确认帧留空，下一帧仍承重才可启动。
        current = contact  # 按连续控制帧确认四轮承重。
        self.settled = torch.where(current.all(1), (self.settled + 1).clamp_max(3), 0)
        self.air |= self.active & ~current[self.rows, self.leg]
        if released is not None:
            self.air |= self.active & released[self.rows, self.leg]
        match = torch.zeros_like(self.active) if error is None else error.abs() < .08
        landed = self.active & self.air & match & current[self.rows, self.leg]
        self.stable = torch.where(landed, self.stable + 1, 0)
        done = self.stable >= 3
        self.settled = torch.where(done, self.settled.clamp_max(2), self.settled)
        self.stable.masked_fill_(done, 0)
        return self._finish(done)

    def _finish(self, done):
        self.index += done.long()
        return super()._finish(done)

    def select(self, lidar, grid, safe, pos, yaw, contact):
        step = self.index.clamp_max(len(self.order)-1)
        leg = self.order[step, 0]
        point = self.landings[step]
        dx, dy, dz = (point - pos).unbind(1)
        x = yaw.cos()*dx + yaw.sin()*dy
        y = yaw.cos()*dy - yaw.sin()*dx
        ready = (self.index < len(self.order)) & self.enabled
        # 提前 14 cm 发布下一落点，允许策略先移重；到达里程也不能跳过承重确认。
        ready &= (pos[:, 0] >= self.knots[step, 0] - .14) & (self.settled >= 3) & contact.all(1)
        update = ~self.active & ready
        self.leg = torch.where(update, leg, self.leg)
        self.point = torch.where(update[:, None], point, self.point)
        self.active |= update
        self.swing_frames = torch.where(self.active, self.swing_frames + 1, 0)
        return torch.cat((self.codes[self.leg], torch.stack((x, y, dz), 1),
                          self.active[:, None]), 1) * self.active[:, None]

    def travel_limit(self):
        """等待下一步只能到起摆点，未确认落地不能跨入下一步。"""
        step = self.index.clamp_max(len(self.order)-1)
        begin, end = self.knots[step, :2].unbind(1)
        return torch.where(self.index < len(self.order), torch.where(self.active, end, begin), torch.inf)

    def reference(self, base_x):
        """按当前单步锁定参考里程，防止机身冲过换步点后提前奖励下一只轮。"""
        step = self.index.clamp_max(len(self.order)-1)
        previous = torch.where(step == 0, 0., self.knots[step-1, 1])
        ref = torch.where(self.index < len(self.order), base_x.maximum(previous).minimum(self.travel_limit()),
                          base_x.clamp_min(self.knots[-1, 1]))
        px, lift, _ = self.course.path(ref)
        # 前轮先滚到本桩前沿再等待，给同侧后轮留出直径 15.3 cm 和 3 mm 余量。
        # 前后轮在同一桩的时间很短，延用前轮下一步起摆时刻作为滚动终点会太晚。
        front = self.course.knots[:2]
        j = (ref[:, None, None] >= front[None, :, :3, 1]).sum(2) - 1
        lane = self.course.rows[:2]
        k = j.clamp_min(0)
        start = front[lane, k, 1]
        end = self.course.knots[2:][lane, k, 1]
        u = ((ref[:, None] - start)/(end - start)).clamp(0., 1.)
        rolling = torch.lerp(front[lane, k, 3], front[lane, k+1, 2], u)
        support = (j >= 0) & (ref[:, None] < front[lane, k+1, 0])
        px[:, :2] = torch.where(support, rolling, px[:, :2])
        return px, CLEARANCE*lift
