"""教师训练用的简化梅花桩场地，坐标相对出生点，以米为单位。"""

import numpy as np
import trimesh
import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass


from isaaclab.terrains.trimesh import mesh_terrains
from .stones_layout import HEIGHT, LENGTH, PLATFORM_SIZE, SUPPORTS


def stones_mesh(difficulty, cfg):
    meshes, center = mesh_terrains.flat_terrain(difficulty, cfg)
    start_x = center[0] - (LENGTH - PLATFORM_SIZE) / 2
    for x, y, size in SUPPORTS:
        block = trimesh.creation.box((size, size, HEIGHT))
        block.apply_translation((start_x + x, center[1] + y, HEIGHT / 2))
        meshes.append(block)
    return meshes, np.array([start_x, center[1], HEIGHT])


@configclass
class StonesMeshCfg(terrain_gen.MeshPlaneTerrainCfg):
    function = stones_mesh


class StonesTerrainGenerator(terrain_gen.TerrainGenerator):
    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        # 记录实际抽到的地形，兼容训练的按列排布和回放的随机排布。
        if not self.cfg.flat_tiles:
            self.cfg.flat_tiles = [[False] * self.cfg.num_cols for _ in range(self.cfg.num_rows)]
        self.cfg.flat_tiles[row][col] = not isinstance(sub_terrain_cfg, StonesMeshCfg)
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)


@configclass
class StonesTerrainGeneratorCfg(terrain_gen.TerrainGeneratorCfg):
    class_type = StonesTerrainGenerator
    flat_tiles: list = []


DOG_W1_STONES_TERRAIN_CFG = StonesTerrainGeneratorCfg(
    size=(8.0, 8.0), border_width=2.0, num_rows=1, num_cols=1, curriculum=False,
    sub_terrains={"stones": StonesMeshCfg(proportion=1.0)},
)
