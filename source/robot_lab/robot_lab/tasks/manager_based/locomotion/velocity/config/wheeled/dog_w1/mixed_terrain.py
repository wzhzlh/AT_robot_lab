# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Mixed curriculum terrain generator combining flat, slope, sand(long_bars), stairs, tires, and wall."""

from __future__ import annotations

import numpy as np
import trimesh

import isaaclab.terrains as terrain_gen
from isaaclab.terrains.trimesh import mesh_terrains
from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshPlaneTerrainCfg
from isaaclab.utils import configclass

from .tires_traversal import TIRE_HEIGHT, TIRE_INNER_RADIUS, TIRE_OUTER_RADIUS, TIRE_SPACING


def wall_arena_terrain(
    difficulty: float, cfg: MeshWallTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create a flat tile with a square perimeter wall whose height scales with difficulty."""
    meshes, origin = mesh_terrains.flat_terrain(difficulty, cfg)
    wall_height = float(cfg.min_height + np.clip(difficulty, 0.0, 1.0) * (cfg.max_height - cfg.min_height))
    half = float(cfg.arena_half_size)
    thick = float(cfg.thickness)
    span = 2.0 * half + 2.0 * thick

    cx, cy = origin[0], origin[1]
    z_center = wall_height * 0.5

    # 四面围墙：无论指令方向（前/后/左/右），行进一定距离后均会遇到墙体。
    wall_specs = [
        ((thick, span, wall_height), (cx + half + thick * 0.5, cy, z_center)),
        ((thick, span, wall_height), (cx - half - thick * 0.5, cy, z_center)),
        ((span, thick, wall_height), (cx, cy + half + thick * 0.5, z_center)),
        ((span, thick, wall_height), (cx, cy - half - thick * 0.5, z_center)),
    ]
    for extents, pos in wall_specs:
        box = trimesh.creation.box(extents=extents)
        box.apply_translation(pos)
        meshes.append(box)
    return meshes, origin


@configclass
class MeshWallTerrainCfg(MeshPlaneTerrainCfg):
    """Configuration for a square perimeter wall sub-terrain."""

    function = wall_arena_terrain
    min_height: float = 0.08
    max_height: float = 0.30
    thickness: float = 0.10
    arena_half_size: float = 2.1


def mixed_tire_array_terrain(
    difficulty: float, cfg: MeshMixedTireArrayTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create a tire array sub-terrain with tire height scaled by curriculum difficulty."""
    meshes, origin = mesh_terrains.flat_terrain(difficulty, cfg)
    outer_radius = TIRE_OUTER_RADIUS
    inner_radius = TIRE_INNER_RADIUS
    tire_height = float(cfg.min_height + np.clip(difficulty, 0.0, 1.0) * (cfg.max_height - cfg.min_height))
    segments = 12
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    z_bottom = 0.0
    z_top = tire_height

    ring_vertices = np.vstack(
        [
            np.column_stack((outer_radius * np.cos(angles), outer_radius * np.sin(angles), np.full(segments, z_bottom))),
            np.column_stack((outer_radius * np.cos(angles), outer_radius * np.sin(angles), np.full(segments, z_top))),
            np.column_stack((inner_radius * np.cos(angles), inner_radius * np.sin(angles), np.full(segments, z_bottom))),
            np.column_stack((inner_radius * np.cos(angles), inner_radius * np.sin(angles), np.full(segments, z_top))),
        ]
    )
    faces = []
    for index in range(segments):
        nxt = (index + 1) % segments
        outer_bottom, outer_top = index, segments + index
        inner_bottom, inner_top = 2 * segments + index, 3 * segments + index
        outer_bottom_next, outer_top_next = nxt, segments + nxt
        inner_bottom_next, inner_top_next = 2 * segments + nxt, 3 * segments + nxt
        faces.extend(
            [
                (outer_bottom, outer_bottom_next, outer_top_next),
                (outer_bottom, outer_top_next, outer_top),
                (inner_bottom, inner_top_next, inner_bottom_next),
                (inner_bottom, inner_top, inner_top_next),
                (outer_top, outer_top_next, inner_top_next),
                (outer_top, inner_top_next, inner_top),
                (outer_bottom, inner_bottom_next, outer_bottom_next),
                (outer_bottom, inner_bottom, inner_bottom_next),
            ]
        )
    tire_mesh = trimesh.Trimesh(vertices=ring_vertices, faces=np.asarray(faces), process=True)

    tile_center_x, tile_center_y = origin[:2]
    rng = np.random.default_rng(np.random.randint(0, 2**32, dtype=np.uint32))
    grid_spacing = 2 * TIRE_SPACING
    grid_offsets = (np.arange(6) - 2.5) * grid_spacing
    array_centers = []
    for offset_x in grid_offsets:
        for offset_y in grid_offsets:
            # 中心留出平坦起步区
            if abs(offset_x) < 1.0 and abs(offset_y) < 1.0:
                continue
            array_centers.append((tile_center_x + offset_x, tile_center_y + offset_y))
    rng.shuffle(array_centers)

    for array_center_x, array_center_y in array_centers:
        for row in range(2):
            for column in range(2):
                center_x = array_center_x + (column - 0.5) * TIRE_SPACING
                center_y = array_center_y + (row - 0.5) * TIRE_SPACING
                tire = tire_mesh.copy()
                tire.apply_translation((center_x, center_y, 0.0))
                meshes.append(tire)
    return meshes, origin


@configclass
class MeshMixedTireArrayTerrainCfg(MeshPlaneTerrainCfg):
    """Configuration for a curriculum-scaled tire array sub-terrain."""

    function = mixed_tire_array_terrain
    min_height: float = 0.06
    max_height: float = TIRE_HEIGHT


DOG_W1_MIXED_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            platform_width=1.5,
            slope_range=(0.0, 0.36),
        ),
        "sand": terrain_gen.MeshRepeatedBoxesTerrainCfg(
            proportion=0.10,
            platform_width=1.5,
            object_params_start=terrain_gen.MeshRepeatedBoxesTerrainCfg.ObjectCfg(
                num_objects=12,
                height=0.06,
                size=(0.04, 1.4),
                max_yx_angle=0.0,
                degrees=True,
            ),
            object_params_end=terrain_gen.MeshRepeatedBoxesTerrainCfg.ObjectCfg(
                num_objects=18,
                height=0.18,
                size=(0.04, 1.6),
                max_yx_angle=0.0,
                degrees=True,
            ),
            abs_height_noise=(0.0, 0.0),
            rel_height_noise=(0.8, 1.0),
        ),
        "stairs": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.04, 0.18),
            step_width=0.30,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "tires": MeshMixedTireArrayTerrainCfg(
            proportion=0.20,
            min_height=0.06,
            max_height=TIRE_HEIGHT,
        ),
        "wall": MeshWallTerrainCfg(
            proportion=0.20,
            min_height=0.08,
            max_height=0.30,
            thickness=0.10,
            arena_half_size=2.1,
        ),
    },
)
