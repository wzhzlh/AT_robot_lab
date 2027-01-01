import torch

from .stones_planner import StonesPlanner, CLEARANCE
from .stones_layout import STONE_XY, HEIGHT


# plum_piles 为水平原点，z 为支撑顶面高度，单位为米。
FIXED_TOPS = tuple((x, y, HEIGHT) for x, y in STONE_XY)


class FixedTarget:
    """按图纸里程顺序发布相对落点，不依赖接触力或踩桩确认。"""

    def __init__(self, n, device):
        self.rows = torch.arange(n, device=device)
        self.leg = torch.zeros_like(self.rows)
        self.point = torch.zeros(n, 3, device=device)
        self.active = self.leg.bool()
        self.side = torch.tensor([1., -1., 1., -1.], device=device)
        self.front = torch.tensor([True, True, False, False], device=device)
        self.codes = torch.eye(4, device=device)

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
        self.settle_frames = 12
        self.enabled = torch.ones_like(self.active)

    def reset(self, ids):
        self.active[ids] = False
        self.point[ids] = 0
        self.index[ids] = self.settled[ids] = self.swing_frames[ids] = 0

    def reach_error(self, pos, yaw, thigh, calf):
        # 默认站姿附近的一维线性近似，仅用于判断是否应该换步。
        offset = torch.where(self.front, .257, -.257) + .14 * (1.60 - self.side*(2*thigh + calf))
        dx, dy = (self.point - pos)[:, :2].unbind(1)
        return offset[self.rows, self.leg] - (dx*yaw.cos() + dy*yaw.sin())

    def confirm(self, pos):
        # 仅按里程与固定等待帧推进单步，不依赖接触力或踩桩判断。
        step = self.index.clamp_max(len(self.order)-1)
        arrived = self.active & (pos[:, 0] >= self.knots[step, 1] - .001)
        self.settled = torch.where(arrived, self.settled + 1, 0)
        done = arrived & (self.settled >= self.settle_frames)
        self.settled.masked_fill_(done, 0)
        self.index += done.long()
        self.swing_frames.masked_fill_(done, 0)
        self.active &= ~done
        return done

    def select(self, pos, yaw):
        step = self.index.clamp_max(len(self.order)-1)
        leg = self.order[step, 0]
        point = self.landings[step]
        dx, dy, dz = (point - pos).unbind(1)
        x = yaw.cos()*dx + yaw.sin()*dy
        y = yaw.cos()*dy - yaw.sin()*dx
        ready = (self.index < len(self.order)) & self.enabled
        # 提前 14 cm 发布下一落点，允许策略先移重；不依赖接触力或踩桩确认。
        ready &= pos[:, 0] >= self.knots[step, 0] - .14
        update = ~self.active & ready
        self.leg = torch.where(update, leg, self.leg)
        self.point = torch.where(update[:, None], point, self.point)
        self.active |= update
        self.swing_frames = torch.where(self.active, self.swing_frames + 1, 0)
        return torch.cat((self.codes[self.leg], torch.stack((x, y, dz), 1),
                          self.active[:, None]), 1) * self.active[:, None]

    def travel_limit(self):
        """等待下一步只能到起摆点，未计满等待帧不能跨入下一步。"""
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
