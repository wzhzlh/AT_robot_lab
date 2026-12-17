"""只向控制器提供合成栅格和接触，不能访问场景实例或教师的桩序号。"""

import importlib.util
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location(
    "foot", Path(__file__).resolve().parents[1] / "source/robot_lab/robot_lab/him/foothold.py"
)
foot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(foot)


def setup(centers, floor=False, bridge=False):
    planner = foot.WheelPlanner(1, "cpu")
    grid = torch.zeros(1, 2, 48, 48)
    grid[:, 0] = -0.72
    grid[:, 1] = 1
    logits = torch.full_like(grid, -10.0)
    x = planner.map.gx.view(48, 48) + 0.15
    y = planner.map.gy.view(48, 48)
    surface = (x < (0.30 if not floor else 1.6)) & (y.abs() < 0.6)
    if bridge:
        surface |= (y > 0.1) & (y < 0.3) & (x < 1.1)
    logits[0, 1, surface] = 10
    grid[0, 0, surface] = -0.5
    for cx, cy in centers:
        d = (x - cx).square() + (y - cy).square()
        logits[0, 0] = torch.maximum(logits[0, 0], 3 - d / 0.001)
        grid[0, 0, d < 0.011] = -0.5
    for t in range(3):
        planner.observe(grid, logits, torch.tensor([[0.15, 0.0]]), torch.zeros(1), torch.tensor([t == 0]))
    planner.tick.fill_(44)
    return planner


def run(p, steps, mask=(1, 1, 1, 1), speed=0.39):
    for _ in range(steps):
        wheels = torch.stack((p.to_x, p.to_y + p.side * 0.2, p.to_x * 0), 2)
        out = p.step(wheels, torch.tensor([mask]).bool(), torch.tensor([speed]))
        assert p.in_air.sum() <= 1
    return out


def test_extent_mirror_and_per_wheel_selection():
    for direction in (1, -1):
        a = setup([(0.50, 0.20 * direction), (0.80, -0.20 * direction), (1.1, 0.20 * direction)])
        b = setup([(0.55, 0.20 * direction), (0.80, -0.20 * direction), (1.1, 0.20 * direction)])
        lead = 0 if direction == 1 else 1
        assert 0.035 < b.land[0, lead] - a.land[0, lead] < 0.065
        run(a, 18)
        assert a.in_air[0, lead] and a.in_air.sum() == 1
        assert a.ok.all()


def test_unconfirmed_landing_blocks_next_leg():
    p = setup([(0.50, 0.2), (0.8, -0.2), (1.1, 0.2)])
    run(p, 18)
    run(p, 95, (0, 1, 1, 1))
    assert p.in_air[0, 0] and not p.count.any()
    run(p, 2)
    assert p.count[0, 0] == 1 and p.count.sum() == 1


def test_no_gap_no_lift_and_no_command_no_motion():
    p = setup([], floor=True)
    run(p, 40)
    assert p.x > 0.05 and not p.in_air.any()
    p = setup([(0.50, 0.20), (0.80, -0.20), (1.1, 0.20)])
    run(p, 40, speed=0.0)
    assert not p.in_air.any() and p.x == 0.0


def test_missing_and_invalid():
    p = setup([(0.80, -0.2), (1.1, 0.2)])
    run(p, 140)
    assert p.stopped.all() and not p.in_air.any() and p.x == 0
    p = setup([(0.50, 0.20), (0.80, -0.20), (1.1, 0.20)])
    p.observe(
        torch.zeros(1, 2, 48, 48),
        torch.ones(1, 2, 48, 48) * 10,
        torch.zeros(1, 2),
        torch.zeros(1),
        torch.tensor([True]),
    )
    run(p, 140)
    assert p.stopped.all() and not p.in_air.any() and p.x == 0 and not p.map.hits.any()


def test_only_exposed_lane_swings():
    p = setup([(0.5, -0.2), (1.1, -0.2)], bridge=True)
    run(p, 20)
    assert p.rolling[0, [0, 2]].all()
    assert p.in_air.tolist() == [[False, True, False, False]]


def test_constant_contact_cannot_fake_landing():
    p = setup([(0.50, 0.2), (0.80, -0.2), (1.10, 0.20)])
    run(p, 100)
    assert p.in_air[0, 0] and not p.count.any()


def test_dead_end_in_visible_range():
    p = setup([(0.50, 0.2), (0.80, -0.2)])
    run(p, 100)
    assert p.stopped.all() and p.brake.all() and p.x == 0 and not p.in_air.any()
