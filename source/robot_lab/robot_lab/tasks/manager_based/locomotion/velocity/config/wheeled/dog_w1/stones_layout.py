"""图纸坐标以 scene.xml 的 plum_piles 为水平原点，单位为米，地面为 z=0。"""

PLATFORM_SIZE = .80
START_X = .20
STONE_SIZE = 0.20
HEIGHT = 0.20
PLANNER_STONE_APPROACH_OFFSET = 0.05
# 独立刚体地面高于世界背景平面，避免两个共面的碰撞体。
FLOOR_Z = 0.10
LENGTH = 3.50
CELL = 0.05
# 沿用训练检查点的投影范围，缩小的台面以外栅格为地面。
FULL_SHAPE = (86, 24)
FULL_MIN = (-.60, -.60)
END_X = round(START_X + LENGTH - PLATFORM_SIZE, 2)
# 按前进方向排序，上下排相邻两桩中心错开 0.30 m。
STONE_XY = tuple((round(START_X + PLATFORM_SIZE / 2 + 0.20 + 0.30 * i, 2), 0.20 if i % 2 == 0 else -0.20) for i in range(6))
# 机身走两排桩之间，各轮分别选支撑点。航点与足端目标独立。
ROUTE = tuple(((STONE_XY[i][0] + STONE_XY[i + 1][0]) / 2, 0.0)
              for i in range(0, 6, 2)) + ((END_X, 0.0),)
# 每个矩形由中心 xy 和边长描述，与碰撞几何和栅格共用。
SUPPORTS = ((START_X, 0.0, PLATFORM_SIZE), *((x, y, STONE_SIZE) for x, y in STONE_XY),
            (END_X, 0.0, PLATFORM_SIZE))


GAP_WIDTH = 0.36
GAP_DEPTH = 0.40
GAP_SIZE = 2.0
GAP_BOXES = tuple((x, 0., GAP_SIZE, 0., GAP_DEPTH) for x in (0., GAP_SIZE + GAP_WIDTH))
