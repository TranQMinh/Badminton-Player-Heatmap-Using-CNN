"""Test that tools/augment.py changes labels correctly. Needs numpy and opencv-python. Run: python -m unittest discover tests"""
import random
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import augment as aug

W, H = 400, 200
COURT = {f"x{i}y{j}": (40.0 + 60 * i, 20.0 + 25 * j) for i in range(1, 6) for j in range(1, 7)}
FEET = {"near": [(150.0, 160.0), (180.0, 155.0)], "far": [(210.0, 60.0), None]}


def dots(points):
    """Black image with a white dot per point, to compare new labels with where the white dots really are."""
    img = np.zeros((H, W, 3), np.uint8)
    for p in points:
        cv2.circle(img, (int(p[0]), int(p[1])), 3, (255, 255, 255), -1)
    return img


class Labels(unittest.TestCase):
    def on_dots(self, img, points):
        for u, v in points:
            self.assertGreater(img[min(int(v), H - 1), min(int(u), W - 1)].max(), 100, (u, v))

    def test_flip(self):
        court, feet = aug.flip_labels({"x1y6": (10, 90), "x2y6": (30, 90), "x5y6": (300, 90)}, {"near": [(900, 860), (1000, 850)]}, 1920)
        self.assertEqual(court, {"x5y6": (1910, 90), "x4y6": (1890, 90), "x1y6": (1620, 90)})
        self.assertEqual(feet["near"], [(920, 850), (1020, 860)])  # same numbers as the example in data/README.md
        self.assertEqual(aug.flip_labels({}, FEET, W)[1]["far"], [(190, 60), None])

    def test_crop(self):
        court, feet = aug.crop_labels({"a": (100, 50), "b": (299, 149), "c": (300, 100), "d": None},
                                     {"near": [(90, 100), (150, 100)]}, (100, 50, 200, 100), W, H)
        self.assertEqual(court, {"a": (0, 0), "b": (398, 198), "c": None, "d": None})
        self.assertEqual(feet["near"], [(100, 100), None])  # foot 1 left the image, so the other foot moves to slot 1

    def test_occlusion(self):
        self.assertEqual(aug.occlusion_labels(FEET, lambda u, v: u < 160)["near"], [(180, 155), None])

    def test_labels_follow_pixels(self):
        points = [*COURT.values(), *(p for pair in FEET.values() for p in pair if p)]
        for op in ("flip", "crop125", "crop165"):
            for seed in range(20):
                with self.subTest(op=op, seed=seed):
                    img, court, feet = aug.OPS[op](dots(points), COURT, FEET, random.Random(seed))
                    self.assertEqual(img.shape, (H, W, 3))
                    kept = [p for p in court.values() if p]
                    self.assertGreaterEqual(len(kept), aug.MIN_POINTS)
                    self.on_dots(img, kept + [p for pair in feet.values() for p in pair if p])

    def test_court_color(self):
        img = np.full((H, W, 3), (60, 140, 40), np.uint8)
        cv2.line(img, (100, 0), (100, H), (235, 240, 235), 4)
        out, _, _ = aug.court_color(img, COURT, FEET, random.Random(1))
        self.assertLess(cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[100, 100, 1], 35)  # the line is still white
        self.assertGreater(np.abs(out[100, 200].astype(int) - img[100, 200]).max(), 40)
        self.assertIsNone(aug.court_color(np.full((H, W, 3), 120, np.uint8), COURT, FEET, random.Random(1)))


if __name__ == "__main__":
    unittest.main()
