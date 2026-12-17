"""逐轮过沟，离线动作参考与闭环姿态反馈。学生只从雷达图估计沟沿。"""

import torch
from torch import nn


def edge(z):
    mask = z < -0.49
    far = mask.float().flip(1).argmax(1)
    near = mask.float().argmax(1)
    right = 1.2 - far * 0.05 - 0.36
    d = torch.where(near > 0, (near * 0.05 - 0.4 + right) * 0.5, right)
    y = (torch.arange(20, device=z.device) - 9.5) * 0.05
    slope = (d * y).sum(1) / 1.6625
    x = -d.mean(1) * torch.rsqrt(1 + slope.square())
    return x, slope


def controls(
    h: torch.Tensor,
    p: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    dx: torch.Tensor,
    yaw: torch.Tensor,
):
    # h 含关节参考、支撑力补偿、纵向轮速及四轮摆动权重，p 末两列为逐步轮速偏置
    u = p.T
    pitch = u[0] * g[:, 0] + u[1] * w[:, 1]
    roll = -u[2] * g[:, 1] + u[3] * w[:, 0]
    front = torch.tensor([1.0, 1.0, -1.0, -1.0], device=g.device)
    side = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=g.device)
    df = (
        (pitch[:, None] * front - roll[:, None] * side)
        * (1 - h[:, 50:54] * 1.4).clamp_min(0)
    ).clamp(-35, 35)
    df = df + p[:, 13:17]
    q = h[:, :12] - (df[:, :, None] * h[:, 24:36].reshape(-1, 4, 3)).flatten(1) / 25
    q = q + (u[10][:, None] - 1) * (h[:, :12] - h[:, 12:24])
    wheel = h[:, 40:44] * u[9][:, None] + side * (
        w[:, 2:3] * u[5][:, None] + yaw[:, None] * u[4][:, None] + u[12][:, None]
    )
    wheel = wheel + (dx * u[6] + g[:, 0] * u[7] + w[:, 1] * u[8] + u[11])[:, None]
    q0 = torch.tensor(
        [0.0, -0.8, 0.0, 0.0, 0.8, 0.0, 0.0, -0.8, 0.0, 0.0, 0.8, 0.0], device=g.device
    )
    scale = torch.tensor(
        [-0.125, 0.25, 0.25, 0.125, 0.25, 0.25, 0.125, 0.25, 0.25, -0.125, 0.25, 0.25],
        device=g.device,
    )
    return torch.cat(((q - q0) / scale, wheel / 5), 1)


def expand(p, k):
    bias = p[:, 11 + max(0, k) // 17]
    if k < 0 and p.shape[1] >= 61:
        bias = bias + p[:, 56 + (k + 125) // 25]
    turn = torch.zeros_like(bias)
    if 306 <= k < 366:
        i = 37 + ((k - 306) // 10) * 2
        bias = bias + p[:, i]
        turn = p[:, i + 1]
    # 对角支撑轮的卸载补偿。参数为等效地面反力增量，仍经关节 PD 执行。
    support = p.new_zeros((p.size(0), 4))
    for j, (wheel, t, width) in enumerate(
        [
            (2, 106, 10),
            (2, 115, 10),
            (3, 145, 12),
            (3, 152, 10),
            (1, 335, 10),
            (1, 345, 12),
            (1, 354, 8),
        ]
    ):
        support[:, wheel] += p[:, 49 + j] * max(0.0, 1 - abs(k - t) / width)
    return torch.cat((p[:, :11], bias[:, None], turn[:, None], support), 1)


class StrideStudent(nn.Module):
    def __init__(self, table, params):
        super().__init__()
        self.register_buffer("table", table)
        self.register_buffer("params", params)
        self.register_buffer("ticks", torch.zeros(1, dtype=torch.long))
        self.net = nn.Sequential(
            nn.Linear(2 * 48 * 48 + 3 + 3 * 48 + 32, 192),
            nn.ELU(),
            nn.Linear(192, 96),
            nn.ELU(),
            nn.Linear(96, 2),
        )

    def predict(self, grid: torch.Tensor, h: torch.Tensor):
        valid = (grid[:, 1] > 0.5) & torch.isfinite(grid[:, 0])
        z = torch.where(valid, ((grid[:, 0] + 0.5) * 5).clamp(-1.0, 1.0), 0.0)
        # 将左右回波分带统计，按名义前进位置提供连续的阶段编码。
        bands = z.reshape(-1, 48, 4, 12).mean(3)
        evidence = torch.cat(
            (bands[:, :, :2].mean(2), bands[:, :, 2:].mean(2), valid.float().mean(2)), 1
        )
        phase = (
            1 - (h[:, 44:45] * 16 - torch.arange(-16, 16, device=h.device)).abs() * 0.5
        ).clamp_min(0)
        return self.net(
            torch.cat(
                (
                    evidence * 2,
                    phase * 4,
                    z.flatten(1),
                    valid.float().flatten(1),
                    h[:, 44:45] * 5,
                    h[:, 49:50] * 10,
                    h[:, 50:54].sum(1, keepdim=True),
                ),
                1,
            )
        )

    @torch.jit.export
    def reset(self):
        self.ticks.zero_()

    def forward(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        if self.ticks.numel() != history.size(0):
            self.ticks = torch.zeros_like(history[:, 0], dtype=torch.long)
        self.ticks = torch.where(history[:, -16:].abs().sum(1) == 0, 0, self.ticks)
        idx = self.ticks.clamp_max(self.table.size(0) - 1)
        h = self.table[idx]
        est = self.predict(lidar_elevation, h)
        a = controls(
            h,
            self.params[idx],
            history[:, -54:-51],
            history[:, -57:-54] * 4,
            (est[:, 0] * 0.05).clamp(-0.13, 0.13),
            est[:, 1] * 0.10,
        )
        self.ticks = self.ticks + 1
        return a
