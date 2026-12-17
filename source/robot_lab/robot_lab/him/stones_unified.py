"""无足端规划器的教师和雷达学生，两个历史窗口分别对应策略和电机频率。"""

import torch
from torch import nn


class JointTeacher(nn.Module):
    def __init__(self, flat, stones):
        super().__init__()
        self.flat = flat
        self.stones = stones

    def forward(self, history: torch.Tensor, grid: torch.Tensor, obstacle: torch.Tensor):
        return torch.where(obstacle[:, None], self.stones(history[:, 354:], grid), self.flat(history[:, :354]))


class UnifiedStones(nn.Module):
    def __init__(self, flat, stones):
        super().__init__()
        self.flat = flat
        self.stones = stones
        self.direct = self.unified_stones = self.no_planner = True
        self.motor_hz = 200
        self.gate = nn.Sequential(
            nn.Conv2d(2, 12, 5, 3, 2),
            nn.ELU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(1024, 48),
            nn.ELU(),
            nn.Linear(48, 1),
        )

    def logits(self, grid: torch.Tensor):
        z = grid[:, 0]
        valid = (grid[:, 1] > 0.5) & z.isfinite()
        height = torch.where(valid, ((z + 0.54) * 8).clamp(-2.0, 2.0), 0.0)
        return self.gate(torch.stack((height, valid.float()), 1))

    def forward(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        grid = lidar_elevation
        valid = (grid[:, 1] > 0.5) & grid[:, 0].isfinite()
        # 平面没有足够的高低差。空格不提供障碍证据。
        high = (valid & (grid[:, 0] > -0.57)).flatten(1).sum(1)
        low = (valid & (grid[:, 0] < -0.61)).flatten(1).sum(1)
        cmd = history[:, -51:-48]
        enabled = (cmd[:, 0] > 0.05) & (cmd[:, 1:].abs().amax(1) < 0.1)
        use = (self.logits(grid)[:, 0] > 0.0) & (high > 16) & (low > 16) & enabled
        return torch.where(use[:, None], self.stones(history[:, 354:], grid), self.flat(history[:, :354]))
