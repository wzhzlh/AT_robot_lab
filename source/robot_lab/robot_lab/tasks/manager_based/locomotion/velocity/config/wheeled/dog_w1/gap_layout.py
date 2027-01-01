"""以启动区中心为水平原点，沿 +x 跨沟，+y 为侧坡下行方向。"""
import math

import torch

HEIGHT = .36
NEAR, FAR = .40, .76
CENTER = 1.16
CELL = .04
SHAPE = (73, 45)
SLOPE = 2 * math.atan2(.17365, .98481)
# 中心、尺寸、绕 x 轴旋转角。碰撞体与全图共用同一张图纸。
BOXES = (
    ((0., 0., .18), (.80, .80, HEIGHT), 0.),
    ((CENTER, 0., .18), (.80, .80, HEIGHT), 0.),
    ((1.72, 0., .18), (.32, .80, .36), 0.),
    ((2.04, 0., .12), (.32, .80, .24), 0.),
    ((2.36, 0., .06), (.32, .80, .12), 0.),
    ((0., .886, .1565), (.80, 1.0526, .05), -SLOPE),
)
# 时刻、机身 x 和四轮 x。第一轮起摆前将对角后轮滚到机身下方，末轮起摆前收回对角前轮。
PATH = (
    (0., 0., .257, .257, -.257, -.257),
    (.28, 0., .257, .257, -.257, -.257),
    (1.44, .255, .34, .35, .14, .08),
    (1.94, .315, .835, .35, .14, .08),
    (2.28, .34, .84, .35, .16, .12),
    (2.78, .39, .86, .82, .16, .12),
    (4.18, .77, 1.04, 1., .34, .34),
    (4.68, .82, 1.04, 1., .81, .34),
    (5.02, .855, 1.08, 1.075, .81, .34),
    (5.52, .905, 1.08, 1.075, .81, .82),
    (6.72, CENTER, 1.417, 1.417, .903, .903),
)
SWINGS = (2, 4, 6, 8)


def elevation(device):
    x, y = [(torch.arange(n, device=device) + .5)*CELL - .40 for n in SHAPE]
    grid = torch.zeros(SHAPE, device=device)
    for (cx, cy, cz), (sx, sy, sz), angle in BOXES:
        dy = y - cy + sz/2 * math.sin(angle)
        inside = ((x - cx).abs()[:, None] < sx/2) & (dy.abs() < sy/2 * math.cos(angle))
        top = cz + sz/2 * math.cos(angle) + dy * math.tan(angle)
        grid = torch.where(inside, top, grid)
    return grid
