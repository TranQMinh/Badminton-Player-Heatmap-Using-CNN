"""Thêm ảnh mới trong data/raw/ vào court_images.csv.

Biên soạn cho: Trần Quang Minh – Meloncheo

Cài:  pip install opencv-python
Chạy: python tools/them_anh.py

Tên ảnh phải là <video>_<số frame>.jpg, ví dụ data/raw/tran01_c01_000015.jpg (đúng tên mà cat_clip.py tạo ra).
"""
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from kiem_tra import COLUMNS, read_csv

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
            skipped.append(f"{path.name}: tên phải là <video>_<số frame>, không dấu, không khoảng trắng")
            continue
        video, frame = m[1], str(int(m[2]))
        if (video, frame) in known:
            continue
        # imdecode thay cho imread vì imread trên Windows không mở được đường dẫn có dấu
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            skipped.append(f"{path.name}: không mở được, có thể tải thiếu")
            continue
        known.add((video, frame))
        new.append([video, frame, f"raw/{path.name}", img.shape[1], img.shape[0], ""])
    if new:
        with open(table, "a", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(new)
    print(f"Thêm {len(new)} ảnh vào court_images.csv")
    for line in skipped:
        print(f"Bỏ qua {line}")
    if missing := sorted({r[0] for r in new} - split):
        print(f"Chưa có trong splits.csv, phải thêm tay: {', '.join(missing)}")


if __name__ == "__main__":
    main()
