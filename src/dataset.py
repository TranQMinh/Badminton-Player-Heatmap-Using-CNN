"""Reads images and labels. Splits always come from data/splits.csv, never at random.

    for sample in court_samples("val"): sample.image (path), sample.points (20, 2), sample.visible (20,)
    for sample in foot_samples("val"):  the same with points (2, 2, 2) and visible (2, 2)
                                        [near, far] x [left foot, right foot in the image] x (u, v)

Coordinates are divided by the size of the original image, so they go from 0 to 1. A hidden point is 0, 0.
When a player shows one foot only, it is always stored as the first one, whichever foot it is.
Such a player is marked as not visible here, because the two places could be mixed up.
"""
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.court import POINTS

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Sample:
    video: str
    frame: str
    image: Path
    points: np.ndarray
    visible: np.ndarray

    def read(self):
        """The image as BGR. imdecode also works when a Windows path has accents."""
        return cv2.imdecode(np.fromfile(self.image, np.uint8), cv2.IMREAD_COLOR)


def _rows(name):
    with open(DATA / name, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _images(split):
    """(video, frame) -> row of court_images.csv, for one split."""
    split_of = {r["video"]: r["split"] for r in _rows("splits.csv")}
    return {(r["video"], r["frame"]): r for r in _rows("court_images.csv") if split_of[r["video"]] == split}


def court_samples(split):
    labels = defaultdict(dict)
    for r in _rows("court_points.csv"):
        if r["visible"] == "1":
            labels[r["video"], r["frame"]][r["point"]] = float(r["u"]), float(r["v"])
    samples = []
    for key, row in _images(split).items():
        size = [float(row["width"]), float(row["height"])]
        points = np.array([labels[key].get(p, (0, 0)) for p in POINTS]) / size
        visible = np.array([p in labels[key] for p in POINTS], int)
        samples.append(Sample(*key, DATA / row["image"], points, visible))
    return samples


def foot_samples(split):
    images, found = _images(split), {}
    for r in _rows("labels.csv"):
        key = r["video"], r["frame"]
        if key not in images:
            continue
        row = images[key]
        if key not in found:
            found[key] = Sample(*key, DATA / row["image"], np.zeros((2, 2, 2)), np.zeros((2, 2), int))
        if r["visible1"] == "1" and r["visible2"] == "1":
            side = ["near", "far"].index(r["side"])
            feet = np.array([[r["u1"], r["v1"]], [r["u2"], r["v2"]]], float)
            found[key].points[side] = feet / [float(row["width"]), float(row["height"])]
            found[key].visible[side] = 1
    return list(found.values())
