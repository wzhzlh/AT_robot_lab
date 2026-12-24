import torch

from .stones_layout import CELL, FULL_MIN, FULL_SHAPE, HEIGHT, SUPPORTS


def grid_centers(shape, minimum, device):
    axes = [(torch.arange(n, device=device) + 0.5) * CELL + low for n, low in zip(shape, minimum)]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


class StonesMap:
    def __init__(self, device):
        points = grid_centers(FULL_SHAPE, FULL_MIN, device)
        self.full = torch.zeros(FULL_SHAPE, device=device)
        for x, y, size in SUPPORTS:
            inside = (points[..., 0] - x).abs() < size / 2
            inside &= (points[..., 1] - y).abs() < size / 2
            self.full[inside] = HEIGHT
