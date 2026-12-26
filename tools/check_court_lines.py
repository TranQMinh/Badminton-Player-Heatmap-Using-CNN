"""Check court points: measure whether the 20 points in court_points.csv really lie on the white lines of the image.

Prepared for: Trần Quang Minh – Meloncheo

Install:  pip install opencv-python
Run from the repo root:
    python tools/check_court_lines.py                                  writes data/wip/check_court_lines.csv, largest offset first
    python tools/check_court_lines.py --points court_points_nhu.csv    checks another file

No model is used, only image processing. The script only points out suspicious images and never edits the file.
View and correct them in tools/review_court.html: type the video name and frame number in the search box.

Steps for each image:
    1. Join neighbouring points on the same line into a segment, for example x1y5 with x1y6.
    2. At several spots on each segment, read the brightness perpendicular to the line, 9 pixels to each side.
    3. A spot much brighter than the floor is a white line. Measure the distance from the segment to the centre of the nearest line.
    4. The image's offset is the mean of those distances after dropping the largest 15% (people on the line, text on the court).
Pixels refer to a 1920-wide image. A point that slides along its line is not detected, so checking by eye is still needed.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from check_data import COLUMNS, POINTS, read_csv

DATA = Path(__file__).resolve().parent.parent / "data"
REACH = 9         # pixels, how far to look for a line on each side
STEP = 0.5        # pixels between two brightness readings
CONTRAST = 25     # a line must be at least this much brighter than the floor (0-255 scale)
KEEP = 0.85       # share of the smallest distances to keep
MIN_SAMPLES = 20  # with fewer measured spots than this, give no verdict


def segments():
    """Pairs of neighbouring points on the same line. The centre line x3 is interrupted in front of the net (y3 to y4)."""
    lines = [[f"x{i}y{j}" for j in range(1, 7)] for i in (1, 2, 4, 5)]
    lines += [[f"x{i}y{j}" for i in range(1, 6)] for j in range(1, 7)]
    lines += [["x3y1", "x3y2", "x3y3"], ["x3y4", "x3y5", "x3y6"]]
    lines = [[p for p in line if p in POINTS] for line in lines]
    return [pair for line in lines for pair in zip(line, line[1:])]


def offsets(gray, a, b):
    """Distances from segment ab to the centre of the nearest white line, measured at several spots along the segment."""
    d = b - a
    length = np.hypot(*d)
    if length < 12:
        return []
    normal = np.array([-d[1], d[0]]) / length
    along = a + np.linspace(0.12, 0.88, int(np.clip(length // 25, 3, 12)))[:, None] * d
    steps = np.arange(-REACH, REACH + STEP / 2, STEP)
    where = (along[:, None] + steps[None, :, None] * normal).astype(np.float32)
    light = cv2.remap(gray, where[..., 0], where[..., 1], cv2.INTER_LINEAR).astype(float)
    light = np.clip(light - np.percentile(light, 30, axis=1, keepdims=True) - CONTRAST, 0, None)
    found = []
    for row in light:
        if row.max() <= 20:
            continue  # no line visible here
        bright = np.flatnonzero(row > row.max() / 2)
        bands = np.split(bright, np.flatnonzero(np.diff(bright) > 1) + 1)
        found.append(min(abs(steps[band].mean()) for band in bands))
    return found


def score(gray, points):
    """(mean offset, worst segment), or None if too few spots were measured. points: {name: (u, v)} on a 1920-wide image."""
    each = {}
    for a, b in segments():
        if a in points and b in points:
            if o := offsets(gray, np.array(points[a]), np.array(points[b])):
                each[a, b] = o
    every = np.sort([x for o in each.values() for x in o])
    if len(every) < MIN_SAMPLES:
        return None
    worst = max(each, key=lambda k: np.median(each[k]))
    return float(every[:int(len(every) * KEEP)].mean()), f"{worst[0]}-{worst[1]} off by {np.median(each[worst]):.1f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Measure how far court points are from the white lines")
    ap.add_argument("--points", default=DATA / "court_points.csv", help="court point file to check")
    ap.add_argument("--limit", type=float, default=1.1, help="offset (pixels) above which an image is suspicious")
    args = ap.parse_args()
    courts = defaultdict(dict)
    for r in read_csv(args.points, COLUMNS["court_points.csv"]):
        if r["visible"] == "1":
            courts[r["video"], r["frame"]][r["point"]] = float(r["u"]), float(r["v"])
    images = {(r["video"], r["frame"]): DATA / r["image"] for r in read_csv(DATA / "court_images.csv", COLUMNS["court_images.csv"])}
    rows, unclear = [], 0
    for n, (key, points) in enumerate(courts.items(), 1):
        if n % 300 == 0:
            print(f"  {n}/{len(courts)} images", flush=True)
        gray = cv2.imdecode(np.fromfile(images[key], np.uint8), cv2.IMREAD_GRAYSCALE)
        zoom = 1920 / gray.shape[1]
        if zoom != 1:
            gray = cv2.resize(gray, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
        result = score(gray, {p: (u * zoom, v * zoom) for p, (u, v) in points.items()})
        if result is None:
            unclear += 1
            continue
        rows.append([*key, round(result[0], 2), result[1]])
    rows.sort(key=lambda r: -r[2])
    out = DATA / "wip" / "check_court_lines.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["video", "frame", "offset_pixels", "worst_segment"], *rows])
    print(f"Measured {len(rows)} images, median {np.median([r[2] for r in rows]):.2f} pixels. {unclear} images have too few visible lines.")
    print(f"{sum(r[2] > args.limit for r in rows)} images are off by more than {args.limit} pixels, look at these first. Wrote {out}")


if __name__ == "__main__":
    main()
