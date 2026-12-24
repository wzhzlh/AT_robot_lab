"""梅花桩前轮支撑补偿。"""

import torch


def front_support_correction(height_error, vertical_speed, lift):
    """支撑前轮意外离地时给出向下的附加力（N）。高度误差单位 m，向上为正。"""
    # 2 mm 死区，至 6 mm 平滑介入。回落时减力，计划摆动时完全退出。
    blend = ((height_error - .002) / .004).clamp(0., 1.)
    force = (1000. * (height_error - .003 + .006 * vertical_speed)).clamp(0., 35.)
    return torch.where(lift == 0., force * blend, 0.)
