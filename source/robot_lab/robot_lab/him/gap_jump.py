"""沟壑专用策略，共享 Flat HIM 主干，雷达学生从历史动作恢复跳跃阶段。"""
import torch
from torch import nn
from .exporter import _HIMPolicyExporter


def jump_actions(obs: torch.Tensor, act: torch.Tensor, params: torch.Tensor, stage: torch.Tensor):
    rows = torch.arange(obs.shape[0], device=obs.device)
    p = params[rows, stage]
    gain = params[rows, 8 + (stage > 0).long() + (stage >= 6).long()]
    g = obs[:, -54:-51]
    w = obs[:, -57:-54] * 4.
    pitch = gain[:, 0]*g[:, 0] + gain[:, 1]*w[:, 1]
    roll = gain[:, 2]*g[:, 1] + gain[:, 3]*w[:, 0]
    bend = gain[:, 4]*g[:, 0] + gain[:, 5]*w[:, 1]
    sign = torch.tensor([-1., 1., -1., 1.], device=obs.device)
    front = torch.tensor([1., 1., -1., -1.], device=obs.device)
    bias = (pitch[:, None]*sign*front + roll[:, None]).clamp(-.45, .45)
    hips = .15 * act[:, :12:3]
    thighs = p[:, [0,0,2,2]]*sign*4 + .08*act[:, 1:12:3]
    calves = p[:, [1,1,3,3]]*sign*4 + .08*act[:, 2:12:3]
    thighs = thighs + 4*(bend.clamp(-.4, .4)[:, None]*sign - .5*bias)
    legs = torch.stack((hips, thighs, calves + 4*bias), 2).flatten(1)
    return torch.cat((legs, p[:, [4,4,5,5]]), 1)


class GapJumpStudent(_HIMPolicyExporter):
    def __init__(self, teacher, params):
        super().__init__(teacher)
        self.requires_grad_(False)
        self.register_buffer("params", params)
        # 兼容旧教师。首尾阶段靠沟沿触发和回合重置退出。
        duration = params.new_tensor([7,5,4,4,4,4,5,7], dtype=torch.long)
        if params.size(0) == 12:
            duration[1:7] = params[11].long()
        self.register_buffer("duration", duration)
        self.edge = nn.Sequential(nn.Linear(48 * 48, 64), nn.ELU(), nn.Linear(64, 1))

    @torch.jit.export
    def logits(self, grid: torch.Tensor):
        z = grid[:, 0]
        valid = (grid[:, 1] > .5) & torch.isfinite(z)
        return self.edge(torch.where(valid, ((z+.58)*4.).clamp(-1.,1.), 0.).flatten(1)).squeeze(1)

    def forward(self, history: torch.Tensor, lidar_elevation: torch.Tensor):
        # 轮速目标在阶段内固定。六帧历史足以恢复各段持续步数，无额外时钟输入。
        wheel = history.reshape(-1, 6, 59)[:, :, 55:59:2]
        dist = (wheel[:, :, None] - self.params[None, None, :8, 4:]).square().sum(3)
        past = torch.where(wheel.abs().sum(2) > 0., dist.argmin(2), 0)
        prev = past[:, -1]
        age = (past == prev[:, None]).long().sum(1)
        stage = torch.where(prev == 0, (self.logits(lidar_elevation) > 0.).long(),
                            prev + (age >= self.duration[prev]).long())
        features = self.proprio_features(history)
        zeros = torch.zeros_like(features[:, :32])
        act = self.actor(torch.cat((features, zeros), 1))
        return jump_actions(history, act, self.params.expand(history.shape[0], -1, -1), stage)


class FlatActor(_HIMPolicyExporter):
    def forward(self, history: torch.Tensor):
        features = self.proprio_features(history)
        return self.actor(torch.cat((features, torch.zeros_like(features[:, :32])), 1))
