"""检查沟壑图纸、地图栅格和按轮跨沟顺序。"""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(next((Path(__file__).resolve().parents[1]/"source").rglob("dog_w1/gap_layout.py")).parent))
from gap_layout import BOXES, CELL, CENTER, FAR, HEIGHT, NEAR, PATH, SHAPE, SWINGS, elevation
sys.path.pop(0)


class GapTests(unittest.TestCase):
    def test_course(self):
        grid = elevation("cpu")
        self.assertEqual(tuple(grid.shape), (73, 45))
        self.assertEqual(SHAPE, (73, 45))
        self.assertAlmostEqual(FAR-NEAR, .36)
        self.assertAlmostEqual(CENTER, 1.16)
        self.assertAlmostEqual(CELL*20, .80)
        self.assertTrue((grid[:20, :20] == HEIGHT).all())
        self.assertTrue((grid[20:29] == 0.).all())
        self.assertTrue((grid[29:49, :20] == HEIGHT).all())
        for i, h in enumerate((.36, .24, .12)):
            self.assertTrue((grid[49+i*8:57+i*8, :20] == h).all())
        center, size, angle = BOXES[-1]
        self.assertEqual(center, (0., .886, .1565))
        self.assertEqual(size, (.8, 1.0526, .05))
        self.assertAlmostEqual(angle, -2 * math.atan2(.17365, .98481))
        slope = grid[0, 20:44]
        torch.testing.assert_close(-slope.diff()/CELL, torch.full_like(slope[:-1], -math.tan(angle)))
        self.assertFalse(grid[20:, 20:].any())

    def test_single_wheel(self):
        path = torch.tensor(PATH)
        self.assertTrue((path[:, 0].diff() > 0).all())
        feet = path[:, 2:]
        for leg, index in enumerate(SWINGS):
            self.assertTrue((feet[:index+1, leg] <= NEAR-.04).all())
            self.assertTrue((feet[index+1:, leg] >= FAR+.04).all())
            self.assertAlmostEqual(PATH[index+1][0]-PATH[index][0], .5)
        self.assertTrue((feet[-1] < CENTER+.36).all())
        self.assertTrue((feet[:, :2]-feet[:, 2:] > .16).all())


if __name__ == "__main__":
    unittest.main()
