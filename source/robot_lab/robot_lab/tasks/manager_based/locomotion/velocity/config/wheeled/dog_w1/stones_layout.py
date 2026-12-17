"""图纸坐标以起点平台中心为水平原点，单位为米，地面为 z=0。"""

PLATFORM_SIZE = 1.20
STONE_SIZE = 0.20
HEIGHT = 0.20
PLANNER_STONE_APPROACH_OFFSET = 0.05
# 独立刚体地面高于世界背景平面，避免两个共面的碰撞体。
FLOOR_Z = 0.10
LENGTH = 4.30
CELL = 0.05
LOCAL_SHAPE = (32, 20)
LOCAL_MIN = (-0.40, -0.50)
FULL_SHAPE = (round(LENGTH / CELL), round(PLATFORM_SIZE / CELL))
FULL_MIN = (-PLATFORM_SIZE / 2, -PLATFORM_SIZE / 2)
END_X = LENGTH - PLATFORM_SIZE
# 按前进方向排序，上下排相邻两桩中心错开 0.30 m。
STONE_XY = tuple((round(PLATFORM_SIZE / 2 + 0.20 + 0.30 * i, 2), 0.20 if i % 2 == 0 else -0.20) for i in range(6))
# 机身走两排桩之间，各轮分别选支撑点。航点与足端目标独立。
ROUTE = tuple(((STONE_XY[i][0] + STONE_XY[i + 1][0]) / 2, 0.0)
              for i in range(0, 6, 2)) + ((END_X, 0.0),)
# 每个矩形由中心 xy 和边长描述，与碰撞几何和栅格共用。
SUPPORTS = ((0.0, 0.0, PLATFORM_SIZE), *((x, y, STONE_SIZE) for x, y in STONE_XY),
            (END_X, 0.0, PLATFORM_SIZE))


def elevation_contract():
    """教师真值高程图的回放导出参数，尺寸均按 x、y 排列。"""
    return {
        "cell_size_m": CELL, "frame": "gravity_aligned_base_yaw_x_forward_y_left_z_up",
        "local_shape_xy": list(LOCAL_SHAPE), "local_min_xy_m": list(LOCAL_MIN),
        "local_z_reference": "base_origin", "cell_sampling": "cell_centers",
        "teacher_center_frame": "gravity_aligned_base_yaw", "teacher_center_z": "cube_midpoint",
        "center_order_xy_m_from_start": [list(xy) for xy in STONE_XY],
        "full_shape_xy": list(FULL_SHAPE), "full_min_xy_m_from_start": list(FULL_MIN),
        "full_z_reference": "floor", "floor_z_m": 0.0, "support_top_z_m": HEIGHT,
    }


# 教师继续使用原来的局部真值图，学生以倒装雷达中心为原点。
LIDAR_XYZ = (0.15, 0., 0.20)
LIDAR_SHAPE = (48, 48)
LIDAR_MIN = (-1.2, -1.2)
SCAN_HZ = 10
GRID_HZ = 50
MEMORY_S = 4.0


def lidar_contract():
    return {
        "cell_size_m": CELL, "frame": "mid360_yaw", "cell_sampling": "cell_centers",
        "local_shape_xy": list(LIDAR_SHAPE), "local_min_xy_m": list(LIDAR_MIN),
        "local_z_reference": "mid360_origin", "local_axes": "x_forward_y_right_height_up",
        "mount_xyz_m": list(LIDAR_XYZ), "mount_rpy_deg": [180., 0., 0.],
        "scan_hz": SCAN_HZ, "grid_hz": GRID_HZ, "memory_s": MEMORY_S,
        "student_tensor": {"name": "lidar_elevation", "dtype": "float32",
                           "shape": ["batch", 2, *LIDAR_SHAPE],
                           "channels": ["height_m_relative_to_mid360", "valid_0_or_1"],
                           "unknown": [0.0, 0.0]},
    }


def lidar_elevation_tensor(height_m, valid=None):
    """将已投影到局部栅格的雷达高程及有效掩码封装为学生输入。"""
    import torch

    if height_m.ndim != 3 or tuple(height_m.shape[1:]) != LIDAR_SHAPE:
        raise ValueError(f"雷达高程应为 [batch, {LIDAR_SHAPE[0]}, {LIDAR_SHAPE[1]}]")
    height = height_m.to(torch.float32)
    observed = torch.isfinite(height)
    if valid is not None:
        if valid.shape != height.shape or valid.dtype != torch.bool or valid.device != height.device:
            raise ValueError("有效掩码须与高程同形状、同设备，且为布尔张量。")
        observed &= valid
    return torch.stack((torch.where(observed, height, 0.), observed.float()), dim=1)

# 沟壑独立场景，碰撞体、教师裁剪和雷达共用平台边界。
GAP_WIDTH = 0.36
GAP_DEPTH = 0.40
GAP_SIZE = 2.0
GAP_BOXES = tuple((x, 0., GAP_SIZE, 0., GAP_DEPTH) for x in (0., GAP_SIZE + GAP_WIDTH))


def gap_lidar_contract():
    return {**lidar_contract(), "gap_width_m": GAP_WIDTH, "gap_depth_m": GAP_DEPTH}
