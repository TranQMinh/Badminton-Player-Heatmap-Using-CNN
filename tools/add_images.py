"""Add new images in data/raw/ to court_images.csv.

Prepared for: Trần Quang Minh – Meloncheo

Install:  pip install opencv-python
Run:      python tools/add_images.py

Images must be named <video>_<frame number>.jpg, for example data/raw/match01_c01_000015.jpg (the names cut_clips.py creates).
"""
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from check_data import COLUMNS, read_csv

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    table = DATA / "court_images.csv"
    known = {(r["video"], r["frame"]) for r in read_csv(table, COLUMNS[table.name])}
    split = {r["video"] for r in read_csv(DATA / "splits.csv", COLUMNS["splits.csv"])}
    new, skipped = [], []
    for path in sorted((DATA / "raw").glob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        m = re.fullmatch(r"([A-Za-z0-9_]+)_(\d+)", path.stem)
        if not m:
            skipped.append(f"{path.name}: name must be <video>_<frame number>, plain letters, no spaces")
            continue
        video, frame = m[1], str(int(m[2]))
        if (video, frame) in known:
            continue
        # imdecode instead of imread because imread on Windows cannot open paths with non-ASCII characters
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            skipped.append(f"{path.name}: cannot be opened, the download may be incomplete")
            continue
        known.add((video, frame))
        new.append([video, frame, f"raw/{path.name}", img.shape[1], img.shape[0], ""])
    if new:
        with open(table, "a", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(new)
    print(f"Added {len(new)} images to court_images.csv")
    for line in skipped:
        print(f"Skipped {line}")
    if missing := sorted({r[0] for r in new} - split):
        print(f"Not in splits.csv yet, add by hand: {', '.join(missing)}")


if __name__ == "__main__":
    main()
