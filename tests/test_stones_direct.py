"""纯网络学生不依赖教师规划、时间进度或无效栅格高度。"""

import importlib.util
from pathlib import Path
import torch
import pytest

spec = importlib.util.spec_from_file_location(
    "direct", Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/him/stones_direct.py"
)
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)


@torch.no_grad()
@pytest.mark.parametrize("absolute", [True, False])
def test_direct_inputs(absolute):
    torch.manual_seed(43)
    model = torch.jit.script(direct.DirectStonesStudent(absolute=absolute).eval())
    h = torch.randn(3, 354)
    h[:, -51:-48] = torch.tensor([0.39, 0.0, 0.0])
    g = torch.zeros(3, 2, 48, 48)
    g[:, 0] = -0.48
    g[:, 1, 28:34, 16:23] = 1
    a = model(h, g)
    assert a.shape == (3, 16) and model.no_planner
    assert not torch.allclose(a, model(h, g.flip(3)))
    h.view(3, 6, 59)[:, :, :2] = 100.0
    g[:, 0][g[:, 1] == 0] = torch.nan
    torch.testing.assert_close(a, model(h, g))
    h[:, -51:-48] = 0.0
    assert not model(h, g).any()
