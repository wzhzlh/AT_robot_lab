"""强制分类器报沟，检查盲区、平面、非前进指令和缓冲后的动作选择。"""

import importlib.util
from pathlib import Path

import torch
from torch import nn

spec = importlib.util.spec_from_file_location(
    "gap_direct", Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/him/gap_direct.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@torch.no_grad()
def test_flat_and_recovery():
    net = module.GapDirectStudent(nn.Linear(354, 16))
    for param in net.parameters():
        param.zero_()
    net.centers.copy_(torch.arange(1.0, 9.0)[:, None].expand(8, 4))
    net.heads[:, 0, :] = 1.0
    net.motion[-1].bias[7] = 1.0
    net.scan[-1].bias[1] = 1.0
    policy = torch.jit.script(net.eval())
    h = torch.zeros(9, 354)
    h[:, -51] = 1.2
    grid = torch.ones(9, 2, 48, 48)
    grid[:, 0] = -0.5
    grid[1, 1] = 0
    grid[1, 0] = torch.nan
    grid[2, 1, 29:36] = 0
    grid[3, 1, 36:] = 0
    grid[4:7, 1, 36:42] = 0
    h[4, -51] = 0
    h[5, -50] = 0.3
    h[7:, :].view(2, 6, 59)[:, :, 55:] = 8.0
    h[7, -57] = 0.5
    expected = torch.zeros(9, 16)
    expected[6:8] = 1.0
    torch.testing.assert_close(policy(h, grid), expected)
    # 即使助跑分类器被近端盲区误导，也不应切换策略。
    policy.scan[-1].bias[0] = 2.0
    torch.testing.assert_close(policy(h[:3], grid[:3]), expected[:3])
