"""相同本体观测下只改变扫描结果，检查地形控制的因果响应。"""
import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "terrain", Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/him/stones_terrain.py"
)
terrain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(terrain)


class Probe(torch.nn.Module):
    def forward(self, history: torch.Tensor, grid: torch.Tensor):
        # 令左前腿的输出携带进度，分离原学生与新增地形控制层的响应。
        out = torch.zeros_like(history[:, :16])
        out[:, 3] = history[:, -59] + 1.
        return out


def test_terrain_controls_start_leg_and_roll():
    policy = torch.jit.script(terrain.TerrainFeedback(Probe()))
    grid = torch.zeros(5, 2, 48, 48)
    grid[:, 0] = -.72
    grid[:4, 1] = 1.
    grid[0, 0, 29:33, 18:22] = -.52
    grid[0, 0, 35:39, 26:30] = -.52
    grid[1] = grid[0].flip(2)
    grid[2, 0] = -.52
    grid[4, 0] = float("nan")
    state = policy.observe(grid, torch.zeros(5), torch.zeros(5,3))
    assert state[:,2].tolist() == [1., -1., 2., 0., 0.]
    h = torch.zeros(5,354)
    assert policy(h, grid, state).count_nonzero() == 0
    h[:,-51] = .39
    actions = policy(h, grid, state)
    assert actions[0,3] == actions[1,0] == 1.
    assert actions[0,0] == actions[1,3] == 0.
    assert actions[2,:12].count_nonzero() == 0 and (actions[2,12:] > 0).all()
    assert actions[3:].count_nonzero() == 0
    lost = policy.observe(torch.zeros_like(grid),torch.ones(5),state)
    assert policy(h, grid, lost).count_nonzero() == 0


def test_shifted_second_stone_delays_phase():
    policy = terrain.TerrainFeedback(Probe())
    grid = torch.zeros(2,2,48,48)
    grid[:,0] = -.72
    grid[:,1] = 1.
    grid[:,0,27:31,18:22] = -.52
    grid[0,0,33:37,26:30] = -.52
    grid[1,0,34:38,26:30] = -.52
    state = torch.tensor([[1.,0.,1.]]).repeat(2,1)
    update = policy.observe(grid,torch.full((2,),.4),state)
    assert update[0,1].abs() < 1e-6
    assert -.00151 <= update[1,1] < 0.
