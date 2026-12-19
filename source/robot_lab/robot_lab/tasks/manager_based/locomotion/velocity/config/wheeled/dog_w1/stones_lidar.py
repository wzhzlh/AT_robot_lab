"""MID-360 的简化首回波模拟与短时高程栅格。供普通 Stones 和历史任务共用。"""

import math

import torch

from .stones_layout import (
    CELL, FLOOR_Z, GRID_HZ, HEIGHT, LIDAR_MIN, LIDAR_SHAPE, LIDAR_XYZ,
    MEMORY_S, SCAN_HZ, SUPPORTS, lidar_elevation_tensor,
)

POINTS_PER_SCAN = 200_000 // SCAN_HZ
CROP_M = 5.0


class StonesLidar:
    """从碰撞场景生成点云，按位姿配准到环境局部坐标，再裁剪到机身航向系。

    倒装雷达跟随机身完整姿态运动，输出以雷达中心为原点的重力对齐高程图。采样为独立随机角度，不复现厂商非重复扫描图样。
    建图使用仿真位姿，不模拟自遮挡、运动畸变、材质反射或真实里程计误差。
    """

    def __init__(self, batch, device, dt, seed, boxes=None):
        if not math.isclose(dt, 1 / GRID_HZ, abs_tol=1e-6):
            raise ValueError("雷达高程图需要 50 Hz 控制周期")
        self.offset = torch.tensor(LIDAR_XYZ, device=device)
        self.period = GRID_HZ // SCAN_HZ
        self.ttl = round(MEMORY_S * GRID_HZ)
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
        axes = [(torch.arange(n, device=device) + .5) * CELL + low for n, low in zip(LIDAR_SHAPE, LIDAR_MIN)]
        self.x, self.y = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)
        self.device = device

    def _key(self, x, y):
        ix = (x / CELL).floor().long() % self.width
        iy = (y / CELL).floor().long() % self.width
        return ix * self.width + iy

    angle_noise = .15
    range_noise = .03

    def _rays(self, rot):
        # 随机射线覆盖水平 360°、垂直 -7° 至 52°，角误差采用 0.15° 的近似标准差。
        angles = torch.rand((2, POINTS_PER_SCAN), generator=self.generator, device=self.device)
        angles = angles * angles.new_tensor([[360.], [59.]])
        angles[1] -= 7.
        if self.angle_noise:
            angles += self.angle_noise * torch.randn(angles.shape, generator=self.generator, device=self.device)
        az, el = torch.deg2rad(angles)
        # 雷达绕 base X 轴旋转 π，Y 和 Z 同时反向。
        rays = torch.stack((el.cos() * az.cos(), -el.cos() * az.sin(), -el.sin()))
        return (rot @ rays).unbind(1)

    def _pose(self, base, quat):
        w, x, y, z = quat.unbind(1)
        rot = torch.stack((
            1 - 2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
            2*(x*y+w*z), 1 - 2*(x*x+z*z), 2*(y*z-w*x),
            2*(x*z-w*y), 2*(y*z+w*x), 1 - 2*(x*x+y*y),
        ), 1).view(-1, 3, 3)
        return base + rot @ self.offset, rot

    def _scan(self, pos, rot):
        x, y, z = pos.split(1, dim=1)
        dx, dy, dz = self._rays(rot)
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
        if self.range_noise:
            distance += self.range_noise * torch.randn(distance.shape, generator=self.generator, device=self.device)
        distance = torch.where(valid, distance, 0.)
        keys = self._key(x + distance * dx, y + distance * dy)
        frame = torch.full_like(self.z, -torch.inf)
        frame.scatter_reduce_(1, keys, torch.where(valid, z + distance * dz, -torch.inf), reduce="amax")
        seen = frame.isfinite()
        self._merge(frame, seen)

    def _merge(self, frame, seen):
        self.z = torch.where(seen, frame, self.z)
        self.stamp.masked_fill_(seen, self.tick)

    def update(self, pos, quat, yaw, reset):
        # 每个环境独立清空历史。10 Hz 更新点云，控制步之间仍重新投影已有观测。
        pos, rot = self._pose(pos, quat)
        self.stamp.masked_fill_(reset.bool().view(-1, 1), -self.ttl)
        if self.tick % self.period == 0:
            self._scan(pos, rot)
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        # 行向前、列向右，保留航向，消除横滚和俯仰。高度相对雷达中心向上为正。
        keys = self._key(pos[:, :1] + c*self.x + s*self.y, pos[:, 1:2] + s*self.x - c*self.y)
        height = self.z[self.rows, keys] - pos[:, 2:3]
        valid = self.tick - self.stamp[self.rows, keys] < self.ttl
        self.tick += 1
        return lidar_elevation_tensor(height.view(-1, *LIDAR_SHAPE), valid.view(-1, *LIDAR_SHAPE))

    def observe(self, env, reset):
        data = env.scene["robot"].data
        return self.update(data.root_pos_w - env.scene.env_origins, data.root_quat_w, data.heading_w, reset)


class StonesLidarMarkers:
    """将单个环境的学生输入绘制成无碰撞的高程方格。"""

    def __init__(self, env_id):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        self.env_id = env_id
        colors = {"low": (.03, .38, 1.), "middle": (.04, .9, .65), "high": (1., .43, .025)}
        self.markers = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/StonesLidar",
            markers={
                name: sim_utils.CuboidCfg(
                    size=(CELL * .78, CELL * .78, .003),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                )
                for name, color in colors.items()
            },
        ))

    def draw(self, sensor, env, grid):
        i = self.env_id
        data = env.scene["robot"].data
        center, _ = sensor._pose(data.root_pos_w[i:i+1], data.root_quat_w[i:i+1])
        yaw = data.heading_w[i]
        c, s = yaw.cos(), yaw.sin()
        height, mask = grid[i].flatten(1)
        valid = (mask > .5) & height.isfinite()
        x, y = sensor.x[valid], sensor.y[valid]
        if not x.numel():
            self.markers.set_visibility(False)
            return
        if not self.markers.is_visible():
            self.markers.set_visibility(True)
        # 与建图索引一致，列向右。显示面抬高 2.5 cm，减轻测距噪声造成的遮挡。
        points = center + torch.stack((c*x + s*y, s*x - c*y, height[valid]), dim=1)
        z = points[:, 2] - env.scene.env_origins[i, 2] - FLOOR_Z
        colors = (z > HEIGHT * .25).int() + (z > HEIGHT * .75).int()
        points[:, 2] += .025
        quat = torch.zeros((len(x), 4), device=x.device)
        quat[:, 0], quat[:, 3] = (yaw / 2).cos(), (yaw / 2).sin()
        self.markers.visualize(points, quat, marker_indices=colors)
