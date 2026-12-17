"""直接关节蒸馏，推理不依赖场景标识、足端目标或教师状态。"""

import torch
from torch import nn


class GapDirectStudent(nn.Module):
    """感知门控的关节专家网络。仅用本体历史和实时栅格，无规划器、时钟和外部切换。"""

    def __init__(self, flat):
        super().__init__()
        self.unified_gap = True
        self.flat = flat.eval()
        self.scan = nn.Sequential(
            nn.Linear(48 * 2 * 8, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 3)
        )
        self.motion = nn.Sequential(nn.Linear(48, 96), nn.ELU(), nn.Linear(96, 9))
        self.register_buffer("centers", torch.zeros(8, 4))
        self.register_buffer("heads", torch.zeros(8, 22, 16))

    def scan_features(self, grid: torch.Tensor):
        z = grid[:, 0]
        valid = (grid[:, 1] > 0.5) & z.isfinite()
        height = torch.where(valid, ((z + 0.5) * 8).clamp(-2.0, 2.0), 0.0)
        return torch.stack((height, valid.float()), 1).reshape(-1, 2, 48, 8, 6).mean(4).flatten(1)

    def motion_features(self, history: torch.Tensor):
        # 用示范动作聚类的径向基特征编码最近六帧，不需要额外相位计数器。
        wheels = history.reshape(-1, 6, 59)[:, :, 55:]
        return (-12.0 * (wheels[:, :, None] - self.centers).square().sum(3)).exp().flatten(1)

    def feedback(self, history: torch.Tensor, base: torch.Tensor):
        return torch.cat((torch.ones_like(base[:, :1]), history[:, -57:-52], base), 1)

    def forward(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        base = self.flat(history)
        scan = self.scan(self.scan_features(lidar_elevation)).argmax(1)
        motion = self.motion(self.motion_features(history)).argmax(1)
        # 起跳后由历史反馈完成腾空和缓冲，避免雷达越过沟沿后在空中切回平地。
        command = history[:, -51:-48]
        forward = (command[:, 0] > 0.05) & (command[:, 1:].abs().amax(1) < 0.1)
        z = lidar_elevation[:, 0, 29:, 16:32]
        valid = (lidar_elevation[:, 1, 29:, 16:32] > 0.5) & z.isfinite()
        # 连续平面和空图均不触发。只接收前方有断面证据的雷达分类。
        high = (valid & (z > -0.65)).float().mean(2)
        # 近端盲区不算沟，缺口前至少要观测到一行连续地面。
        near_bank = (high[:, :-1] > 0.6).float().cumsum(1) > 0
        evidence = (near_bank[:, 1:] & (high[:, 2:] < 0.5)).any(1)
        # 起跳前必须在缺口后再次看到可支撑的区域，避免把视野边界当沟底。
        far_bank = high[:, 3:] > 0.6
        bounded = (
            near_bank[:, 1:-1] & (high[:, 2:-1] < 0.5) & (far_bank.flip(1).float().cumsum(1).flip(1) > 0)
        ).any(1)
        mode = torch.where(forward & evidence & ((scan == 0) | ((scan == 1) & bounded)), scan, 8)
        # 只有确实发出过跳跃命令才能延续空中控制。缓冲后恢复常规行走。
        frames = history.reshape(-1, 6, 59)
        previous = (frames[:, -1, None, 55:] - self.centers[None, 1:]).abs().amax(2).amin(1) < 0.01
        buffered = (frames[:, :, 55:] - self.centers[7]).abs().amax((1, 2)) < 0.01
        settled = (
            buffered
            & (frames[:, :, 5:7].abs().amax((1, 2)) < 0.35)
            & (frames[:, :, 2:5].abs().amax((1, 2)) < 0.115)
            & (frames[:, :, 27:39].abs().amax((1, 2)) < 0.125)
        )
        mode = torch.where(previous & (motion < 8), motion, mode)
        mode = torch.where(settled | (buffered & ~forward), 8, mode)
        action = torch.bmm(self.feedback(history, base)[:, None], self.heads[mode.clamp_max(7)])[:, 0]
        return torch.where((mode == 8)[:, None], base, action)
