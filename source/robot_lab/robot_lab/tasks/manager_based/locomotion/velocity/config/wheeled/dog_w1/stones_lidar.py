"""MID-360 的简化首回波模拟与短时高程栅格。仅用于 Isaac Lab 蒸馏和评估。"""

import math

import torch

from .stones_layout import CELL, FLOOR_Z, HEIGHT, LOCAL_MIN, LOCAL_SHAPE, SUPPORTS, lidar_elevation_tensor

SCAN_HZ = 10
POINTS_PER_SCAN = 200_000 // SCAN_HZ
MEMORY_S = 4.0
CROP_M = 5.0


class StonesLidar:
    """从碰撞场景生成点云，按位姿配准到环境局部坐标，再裁剪到机身航向系。

    雷达位于 base 原点，默认同向，可绕 y 轴下倾。采样为独立随机角度，不复现厂商非重复扫描图样。
    建图使用仿真位姿，不模拟自遮挡、运动畸变、材质反射或真实里程计误差。
    """

    def __init__(self, batch, device, dt, seed, boxes=None, pitch_deg=0.):
        self.pitch = math.radians(pitch_deg)
        self.period = round(1 / (SCAN_HZ * dt))
        if self.period < 1 or not math.isclose(self.period * dt, 1 / SCAN_HZ, abs_tol=1e-6):
            raise ValueError("控制周期必须能整分雷达周期")
        self.ttl = round(MEMORY_S / dt)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.boxes = boxes if boxes is not None else (
            (1.55, 0., 8., 0., FLOOR_Z),
            *((a, b, s, FLOOR_Z, FLOOR_Z + HEIGHT) for a, b, s in SUPPORTS),
        )
        self.tick = 0
        self.width = 256
        self.z = torch.zeros(batch, self.width**2, device=device)
        self.stamp = torch.full_like(self.z, -self.ttl, dtype=torch.int32)
        self.rows = torch.arange(batch, device=device)[:, None]
        axes = [(torch.arange(n, device=device) + .5) * CELL + low for n, low in zip(LOCAL_SHAPE, LOCAL_MIN)]
        self.x, self.y = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)
        self.device = device

    def _key(self, x, y):
        ix = (x / CELL).floor().long() % self.width
        iy = (y / CELL).floor().long() % self.width
        return ix * self.width + iy

    def _rays(self, quat):
        # 随机射线覆盖水平 360°、垂直 -7° 至 52°，角误差采用 0.15° 的近似标准差。
        angles = torch.rand((2, POINTS_PER_SCAN), generator=self.generator, device=self.device)
        angles = angles * angles.new_tensor([[360.], [59.]])
        angles[1] -= 7.
        angles += .15 * torch.randn(angles.shape, generator=self.generator, device=self.device)
        az, el = torch.deg2rad(angles)
        rays = torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()))
        if self.pitch:
            c, s = math.cos(self.pitch), math.sin(self.pitch)
            rx, ry, rz = rays.unbind()
            rays = torch.stack((c*rx + s*rz, ry, -s*rx + c*rz))
        w, x, y, z = quat.unbind(1)
        rot = torch.stack((
            1 - 2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
            2*(x*y+w*z), 1 - 2*(x*x+z*z), 2*(y*z-w*x),
            2*(x*z-w*y), 2*(y*z+w*x), 1 - 2*(x*x+y*y),
        ), 1).view(-1, 3, 3)
        return (rot @ rays).unbind(1)

    def _scan(self, pos, quat):
        x, y, z = pos.split(1, dim=1)
        dx, dy, dz = self._rays(quat)
        # 射线与轴对齐盒体求交，最近交点遮挡后方支撑面，包括桩侧壁。
        def inv(component):
            return torch.where(component.abs() < 1e-8, 1e-8, component).reciprocal()

        ix, iy, iz = inv(dx), inv(dy), inv(dz)
        distance = torch.where(dz < 0, -z * iz, torch.inf)
        for cx, cy, size, bottom, top in self.boxes:
            tx, ty = (cx - x) * ix, (cy - y) * iy
            rx, ry = .5 * size * ix.abs(), .5 * size * iy.abs()
            za, zb = (bottom - z) * iz, (top - z) * iz
            enter = torch.maximum(torch.maximum(tx - rx, ty - ry), torch.minimum(za, zb))
            leave = torch.minimum(torch.minimum(tx + rx, ty + ry), torch.maximum(za, zb))
            distance = torch.where((enter >= 0) & (enter <= leave) & (enter < distance), enter, distance)
        valid = (distance >= .1) & (distance <= CROP_M)
        # 近距离量程噪声按 3 cm 标准差近似。仅保留建图半径内的首回波。
        noise = torch.randn(distance.shape, generator=self.generator, device=self.device)
        distance = torch.where(valid, distance + .03 * noise, 0.)
        keys = self._key(x + distance * dx, y + distance * dy)
        frame = torch.full_like(self.z, -torch.inf)
        frame.scatter_reduce_(1, keys, torch.where(valid, z + distance * dz, -torch.inf), reduce="amax")
        seen = frame.isfinite()
        self.z = torch.where(seen, frame, self.z)
        self.stamp.masked_fill_(seen, self.tick)

    def update(self, pos, quat, yaw, reset):
        # 每个环境独立清空历史。10 Hz 更新点云，控制步之间仍重新投影已有观测。
        self.stamp.masked_fill_(reset.bool().view(-1, 1), -self.ttl)
        if self.tick % self.period == 0:
            self._scan(pos, quat)
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        keys = self._key(pos[:, :1] + c*self.x - s*self.y, pos[:, 1:2] + s*self.x + c*self.y)
        height = self.z[self.rows, keys] - pos[:, 2:3]
        valid = self.tick - self.stamp[self.rows, keys] < self.ttl
        self.tick += 1
        return lidar_elevation_tensor(height.view(-1, *LOCAL_SHAPE), valid.view(-1, *LOCAL_SHAPE))

    def observe(self, env, reset):
        data = env.scene["robot"].data
        return self.update(data.root_pos_w - env.scene.env_origins, data.root_quat_w, data.heading_w, reset)
