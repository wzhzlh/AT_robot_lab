"""图纸坐标以起点平台中心为水平原点，单位为米，地面为 z=0。"""

PLATFORM_SIZE = 1.20
STONE_SIZE = 0.20
HEIGHT = 0.20
PLANNER_STONE_APPROACH_OFFSET = 0.05
# 独立刚体地面高于世界背景平面，避免两个共面的碰撞体。
FLOOR_Z = 0.10
LENGTH = 4.30
CELL = 0.05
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


GAP_WIDTH = 0.36
GAP_DEPTH = 0.40
GAP_SIZE = 2.0
GAP_BOXES = tuple((x, 0., GAP_SIZE, 0., GAP_DEPTH) for x in (0., GAP_SIZE + GAP_WIDTH))
