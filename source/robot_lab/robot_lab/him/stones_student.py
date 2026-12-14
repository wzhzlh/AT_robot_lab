"""DogW1 双输入学生。推理只需要本体历史及高度、有效掩码两通道栅格。"""

import torch
from torch import nn

from .exporter import _HIMPolicyExporter


class StonesStudent(_HIMPolicyExporter):
    def __init__(self, teacher, direct=False):
        super().__init__(teacher)
        self.direct = direct
        self.actor.requires_grad_(direct)
        # 六帧历史保留关节运动与动作变化，辅助判断换步时机。
        self.motion = nn.Sequential(nn.Linear(354, 128), nn.ELU(), nn.Linear(128, 32)) if direct else nn.Identity()
        self.estimator.requires_grad_(False)
        self.history_dim = teacher.num_actor_obs
        self.grid = nn.Sequential(
            nn.Conv2d(2, 16, 3, 2, 1), nn.ELU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ELU(), nn.Flatten(),
            nn.Linear(32 * 4 * 3, 96), nn.ELU(),
        )
        proprio_dim = self.actor[0].in_features - teacher.terrain_latent_dim
        self.fusion = nn.Sequential(
            nn.Linear(96 + proprio_dim, 128), nn.ELU(),
            nn.Linear(128, teacher.terrain_latent_dim), nn.ELU(),
        )

    def encode(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        if history.dim() != 2 or history.size(1) != self.history_dim:
            raise ValueError("本体历史形状不匹配")
        if (lidar_elevation.dim() != 4 or lidar_elevation.size(0) != history.size(0)
                or lidar_elevation.size(1) != 2 or lidar_elevation.size(2) != 32 or lidar_elevation.size(3) != 20):
            raise ValueError("雷达栅格应为 [B,2,32,20]")
        height = lidar_elevation[:, :1]
        valid = (lidar_elevation[:, 1:] > .5) & torch.isfinite(height)
        centered = torch.where(valid, (height + .35).clamp(-.5, .5) * 5., 0.)
        grid = self.grid(torch.cat((centered, valid.float()), 1))
        proprio = self.proprio_features(history)
        latent = self.fusion(torch.cat((grid, proprio.clamp(-5., 5.)), 1))
        if self.direct:
            latent = latent + self.motion(history.clamp(-10., 10.))
        return self.actor(torch.cat((proprio, latent), 1)), latent

    def forward(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        return self.encode(history, lidar_elevation)[0]
