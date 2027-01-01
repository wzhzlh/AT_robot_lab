"""图纸梅花桩的轮心参考轨迹。坐标原点为 plum_piles，四轮顺序 FL、FR、RL、RR。"""

import torch

from .stones_layout import START_X, END_X, FLOOR_Z, HEIGHT, STONE_XY

# 最后一次换步在 2.84 m 完成，随后制动，停车时前轮离台边至少 11 cm。
STOP_X = END_X + .07
WHEEL_Z = FLOOR_Z + HEIGHT + 0.0765
CLEARANCE = 0.075
SETTLE_S = 0.22


def braking_profile(reference):
    """后轮登台后匀减速，返回机身参考位置和速度倍率。"""
    brake = (reference - (STOP_X - .10)).clamp(0., .20)
    x = (reference.clamp_max(STOP_X + .10) - brake.square() / .40).clamp_max(STOP_X)
    return x, 1 - brake / .20


class StonesPlanner:
    """参考机身里程驱动摆动，承重期间沿桩面滚动。按固定等待帧换步。"""

    def __init__(self, device):
        # 每行依次为起摆、落地时的机身参考 x，以及起摆、落地轮心 x。
        # 前轮进入下一桩前，同侧后轮接替当前桩后沿，避免长时间单侧支撑。
        self.knots = torch.tensor([
            [[.32, .44, .575, .74], [.80, .93, .878, 1.34], [1.40, 1.53, 1.478, 1.94], [2., 2.13, 2.078, 2.54]],
            # 右前轮登台后留在平台近端，避免右后轮换步时支撑三角形过于靠前。
            [[.46, .60, .575, 1.04], [1.10, 1.23, 1.178, 1.64], [1.70, 1.83, 1.778, 2.24], [2.30, 2.43, 2.378, 2.64]],
            [[.62, .75, .54, .722], [1.25, 1.38, .87, 1.322], [1.85, 1.98, 1.47, 1.922], [2.45, 2.58, 2.07, 2.54]],
            [[.95, 1.08, .55, 1.022], [1.55, 1.68, 1.17, 1.622], [2.15, 2.28, 1.77, 2.222], [2.71, 2.84, 2.37, 2.62]],
        ], device=device)
        self.rows = torch.arange(4, device=device)
        self.side = torch.tensor([1., -1., 1., -1.], device=device)
        self.roll_start = START_X
        self.first = START_X + torch.tensor([.257, .257, -.257, -.257], device=device)
        self.last = torch.tensor([3.19, 3.19, 2.72, 2.72], device=device)
        self.curve = torch.tensor([.40, .20, .16, .0], device=device)
        self.centers = torch.tensor(STONE_XY, device=device)
        self.targets = torch.stack((self.knots[..., 3], self.side[:, None].expand(-1, 4) * .20), -1)

    def path(self, reference):
        x = reference[:, None]
        index = (x[..., None] > self.knots[:, :, 1]).sum(2)
        begin, end, takeoff, landing = self.knots[self.rows, index.clamp_max(3)].unbind(-1)
        _, previous, _, anchor = self.knots[self.rows, (index - 1).clamp_min(0)].unbind(-1)
        anchor = torch.where(index == 0, self.first, anchor)
        previous = torch.where(index == 0, self.roll_start, previous)
        # 登台后只滚动，不能重新进入最后一次摆动。
        phase = ((x - begin) / (end - begin)).clamp(0, 1)
        lift = 16 * phase.square() * (1 - phase).square()
        swing = takeoff + (landing - takeoff) * phase.square() * (3 - 2 * phase)
        takeoff = torch.where(index == 4, self.last, takeoff)
        begin = torch.where(index == 4, STOP_X, begin)
        u = (x - previous) / (begin - previous)
        # 后轮在桩顶先慢后快，保持对侧后轮摆动时的支撑跨度。
        # 中点最多落后线性轨迹 3.5 cm，系数小于最短轮程 14.8 cm，始终向前滚动。
        rear_on_stone = (self.rows >= 2) & (index > 0) & (index < 4)
        curve = torch.where(index == 4, self.curve, .14 * rear_on_stone)
        roll = anchor + (takeoff - anchor) * u - curve * u * (1 - u)
        return torch.where(x < begin, roll, torch.where(index == 4, self.last, swing)), lift, index
