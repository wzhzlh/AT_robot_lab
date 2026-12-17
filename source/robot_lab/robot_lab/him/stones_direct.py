"""由双通道雷达栅格和本体历史直接预测归一化电机目标。"""

import torch
from torch import nn


class DirectStonesStudent(nn.Module):
    def __init__(self, absolute=False):
        super().__init__()
        self.absolute = absolute
        self.direct = True
        self.motor_hz = 200
        self.no_planner = True
        self.register_buffer(
            "scale", torch.tensor([-0.125, 0.25, 0.25, 0.125, 0.25, 0.25, 0.125, 0.25, 0.25, -0.125, 0.25, 0.25])
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 5, 2, 2),
            nn.ELU(),
            nn.Conv2d(16, 24, 3, 2, 1),
            nn.ELU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 96),
            nn.LayerNorm(96),
            nn.ELU(),
        )
        self.body = nn.Sequential(
            nn.Linear(6 * (57 if absolute else 41), 192), nn.ELU(), nn.Linear(192, 128), nn.ELU()
        )
        self.actor = nn.Sequential(nn.Linear(224, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 16))

    def forward(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        z = lidar_elevation[:, 0]
        valid = (lidar_elevation[:, 1] > 0.5) & z.isfinite()
        height = torch.where(valid, ((z + 0.55) * 8).clamp(-2.0, 2.0), 0.0)
        terrain = self.encoder(torch.stack((height, valid.float()), 1))
        # 保持旧 354 维接口，明确丢弃每帧的两个相位槽位。
        frames = history.reshape(-1, 6, 59)[:, :, 2:]
        body = self.body((frames if self.absolute else frames[:, :, :41]).flatten(1))
        action = self.actor(torch.cat((terrain, body), 1))
        # 关节位置直连和速度阻尼只使用实测本体状态。网络输出归一化修正量与四轮速度。
        if not self.absolute:
            base = (frames[:, -1, 9:21] - 0.52 * frames[:, -1, 25:37]) / self.scale
            action = torch.cat((base + action[:, :12], action[:, 12:]), 1)
        enabled = frames[:, -1, 6:9].abs().amax(1, keepdim=True) > 0.05
        return torch.where(enabled, action, torch.zeros_like(action))
