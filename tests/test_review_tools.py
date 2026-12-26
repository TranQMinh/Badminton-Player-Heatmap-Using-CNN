"""Test tools/check_court_lines.py and the calculations in tools/crosscheck_feet.py. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
try:
    import cv2
    import numpy as np
    import crosscheck_feet
    import check_court_lines
except ImportError:
    cv2 = None

X, Y = [300, 380, 960, 1540, 1620], [200, 260, 420, 600, 860, 960]


@unittest.skipIf(cv2 is None, "needs opencv-python")
class Court(unittest.TestCase):
    def setUp(self):
        self.points = {p: (X[int(p[1]) - 1], Y[int(p[3]) - 1]) for p in check_court_lines.POINTS}
        self.image = np.full((1080, 1920), 90, np.uint8)
        for a, b in check_court_lines.segments():
            cv2.line(self.image, self.points[a], self.points[b], 230, 5)

    def test_right_points(self):
        self.assertLess(check_court_lines.score(self.image, self.points)[0], 0.3)

    def test_shifted_points(self):
        moved = {p: (u + 4, v + 4) for p, (u, v) in self.points.items()}
        self.assertAlmostEqual(check_court_lines.score(self.image, moved)[0], 4, delta=0.5)

    def test_no_lines(self):
        self.assertIsNone(check_court_lines.score(np.full((1080, 1920), 90, np.uint8), self.points))


@unittest.skipIf(cv2 is None, "needs opencv-python")
class Feet(unittest.TestCase):
    def test_gap(self):
        # MediaPipe returns the person's left and right foot, not the order in the image: they must be paired
        self.assertEqual(crosscheck_feet.gap([(10, 0), (50, 0)], [(50, 3), (10, 4)]), 4)
        self.assertEqual(crosscheck_feet.gap([(10, 0)], [(50, 0), (10, 5)]), 5)


if __name__ == "__main__":
    unittest.main()
