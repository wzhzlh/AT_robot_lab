"""从图纸静态栅格提取教师观测，所有局部张量使用重力对齐、机头朝前的坐标系。"""

import torch
from isaaclab.managers import ManagerTermBase

from .stones_layout import FLOOR_Z, CELL, FULL_MIN, FULL_SHAPE, HEIGHT, LOCAL_MIN, LOCAL_SHAPE, STONE_XY, SUPPORTS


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
        local = grid_centers(LOCAL_SHAPE, LOCAL_MIN, device)
        self.x, self.y = local.reshape(-1, 2).T
        self.centers = torch.tensor(STONE_XY, device=device)

    def crop(self, xy, yaw, base_z, flat):
        cos, sin = yaw.cos()[:, None], yaw.sin()[:, None]
        x = xy[:, 0:1] + cos * self.x - sin * self.y
        y = xy[:, 1:2] + sin * self.x + cos * self.y
        ix = ((x - FULL_MIN[0]) / CELL).floor().long()
        iy = ((y - FULL_MIN[1]) / CELL).floor().long()
        inside = (ix >= 0) & (ix < FULL_SHAPE[0]) & (iy >= 0) & (iy < FULL_SHAPE[1]) & ~flat[:, None]
        height = self.full[ix.clamp(0, FULL_SHAPE[0]-1), iy.clamp(0, FULL_SHAPE[1]-1)]
        return torch.where(inside, height, 0.) - base_z[:, None]

    def body_centers(self, xy, yaw, base_z, flat):
        delta = self.centers[None] - xy[:, None, :]
        dx, dy = delta.unbind(dim=-1)
        cos, sin = yaw.cos()[:, None], yaw.sin()[:, None]
        z = (HEIGHT / 2 - base_z[:, None]).expand_as(dx)
        xyz = torch.stack((cos * dx + sin * dy, -sin * dx + cos * dy, z), dim=-1)
        return xyz.masked_fill(flat[:, None, None], 0.)


class _MapTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not hasattr(env, "_dog_w1_stones_map"):
            env._dog_w1_stones_map = StonesMap(env.device)
        self.map = env._dog_w1_stones_map
        self.plane = getattr(env.cfg, "stones_flat_pretraining", False)
        self.flat_mask = torch.ones(env.num_envs, device=env.device, dtype=torch.bool) if self.plane else None

    def pose(self, env):
        data = env.scene["robot"].data
        xy = data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
        flat = self.flat_mask if self.plane else env.command_manager.get_term("base_velocity").flat
        # 石块 tile 的出生原点在平台顶面，平地 tile 的原点在地面。
        base_height = data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        base_z = base_height if self.plane else base_height - FLOOR_Z * (~flat)
        return xy, data.heading_w, base_z, flat


class LocalElevation(_MapTerm):
    def __call__(self, env):
        return self.map.crop(*self.pose(env))


class StoneCenters(_MapTerm):
    def __call__(self, env):
        return self.map.body_centers(*self.pose(env)).flatten(1)


class FullElevation(_MapTerm):
    def __call__(self, env):
        flat = self.flat_mask if self.plane else env.command_manager.get_term("base_velocity").flat
        return self.map.full.reshape(1, -1) * (~flat[:, None])


class MapPose(_MapTerm):
    def __call__(self, env):
        xy, yaw, z, _ = self.pose(env)
        return torch.cat((xy, z[:, None], yaw.cos()[:, None], yaw.sin()[:, None]), dim=1)


class FootPlan(_MapTerm):
    """提供每轮当前落点相对轮心的坐标及规划序号，匹配奖励使用的状态。"""

    def __call__(self, env):
        if self.plane:
            return torch.zeros(env.num_envs, 13, device=env.device)
        feet_cfg = env.scene["robot"]
        foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        body_ids, _ = feet_cfg.find_bodies(foot_names, preserve_order=True)
        feet = feet_cfg.data.body_pos_w[:, body_ids, :2] - env.scene.env_origins[:, None, :2]
        cmd = env.command_manager.get_term("base_velocity")
        if not hasattr(env, "_dog_w1_stone_foot_plan"):
            from .stones_rewards import _foot_plan
            from isaaclab.managers import SceneEntityCfg
            contact_ids, _ = env.scene.sensors["contact_forces"].find_bodies(foot_names, preserve_order=True)
            _foot_plan(env, SceneEntityCfg("robot", body_ids=body_ids),
                       SceneEntityCfg("contact_forces", body_ids=contact_ids))
        plan = env._dog_w1_stone_foot_plan
        target_index = torch.minimum(plan["index"], plan["lengths"] - 1)
        rows = torch.arange(4, device=feet.device)[None]
        targets = plan["targets"][rows, target_index]
        delta = targets - feet
        yaw = env.scene["robot"].data.heading_w
        cos, sin = yaw.cos()[:, None], yaw.sin()[:, None]
        relative = torch.stack((cos * delta[..., 0] + sin * delta[..., 1],
                                -sin * delta[..., 0] + cos * delta[..., 1]), dim=-1)
        sequence = target_index.to(feet.dtype) / (plan["lengths"] - 1).clamp_min(1)
        result = torch.cat((relative, sequence[..., None]), dim=-1).flatten(1)
        # 显式给 Actor 提供相对梅花桩路线中线的横向误差，避免仅从地图纹理间接估计。
        lane_error = (feet_cfg.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]) / 0.6
        lane_error = lane_error.clamp(-1.0, 1.0)[:, None]
        result = torch.cat((result, lane_error), dim=1)
        return result.masked_fill(cmd.flat[:, None], 0.)
