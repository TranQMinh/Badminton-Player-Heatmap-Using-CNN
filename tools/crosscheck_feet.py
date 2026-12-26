"""Cross-check foot labels with a second model: MediaPipe finds the feet again and the result is compared with labels.csv. For labeling ONLY.

Prepared for: Trần Quang Minh – Meloncheo

Install:  pip install -r requirements-label.txt
Run from the repo root:
    python tools/crosscheck_feet.py            writes data/wip/crosscheck_feet.csv, largest disagreement first
    python tools/crosscheck_feet.py --add      adds those players to data/labels_to_review.csv, to open in review_feet.html

labels.csv comes from YOLO. Two different models rarely make the same mistake, so a person should look where they disagree.
The script only points out suspicious labels and never edits labels.csv: when the two disagree, MediaPipe may be the wrong one.

Steps for each player in labels.csv:
    1. From the two labeled feet, compute how many pixels a 2 m tall person covers at that spot (h).
    2. Crop a square around the person, resize it to 512 x 512, and let MediaPipe find the skeleton.
    3. MediaPipe foot = average of heel and toe.
    4. Pair the feet in the closer of the two ways, take the foot that is further off and divide by h.
    5. If this ratio is above --limit, or MediaPipe finds nobody, the player goes on the list.
"""
import argparse
import csv
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from autolabel import DATA, court_for, ground, load_courts, read_csv, read_image, up_vector, write_csv

MODEL = DATA / "wip" / "pose_landmarker_heavy.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
HEEL, TOE = (29, 30), (31, 32)  # MediaPipe landmark numbers: left, right
SIZE = 512
TAG = "two models"              # start of the reason in labels_to_review.csv, so a new run replaces the previous one


def load_model():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if not MODEL.exists():
        print("Downloading the MediaPipe model (30 MB), only once...", flush=True)
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        part = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, part)
        part.replace(MODEL)
    # pass the model as bytes: MediaPipe on Windows cannot open paths with non-ASCII characters
    model = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()), min_pose_detection_confidence=0.3))

    def find(square):
        """Both feet in the SIZE x SIZE square, or None if nobody is found."""
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
        people = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).pose_landmarks
        if not people:
            return None
        p = [(q.x * SIZE, q.y * SIZE) for q in people[0]]
        return [((p[a][0] + p[b][0]) / 2, (p[a][1] + p[b][1]) / 2) for a, b in zip(HEEL, TOE)]
    return find


def feet_of(r):
    return [(float(r["u" + i]), float(r["v" + i])) for i in "12" if r["visible" + i] == "1"]


def body(feet, H, up):
    """Centre and height h (pixels) of a 2 m tall person standing where these feet are."""
    u, v = np.mean(feet, axis=0)
    x, y = ground(H, up, u, v, 0)
    top = H @ np.array([x, y, 1.0]) + up * 2
    head = top[:2] / top[2]
    return (u + head[0]) / 2, (v + head[1]) / 2, float(np.hypot(u - head[0], v - head[1]))


def gap(a, b):
    """a holds the 1 or 2 labeled feet, b the 2 MediaPipe feet."""
    if len(a) == 1:
        return min(math.dist(a[0], q) for q in b)
    return min(max(math.dist(a[0], b[i]), math.dist(a[1], b[1 - i])) for i in (0, 1))


def check(rows, images, courts, find, limit):
    """Returns a list of (relative gap, gap in pixels, label row, reason) and the number of players checked."""
    found, done, last, img = [], 0, None, None
    for n, r in enumerate(rows, 1):
        video, frame, feet = r["video"], int(r["frame"]), feet_of(r)
        if n % 200 == 0:
            print(f"  {n}/{len(rows)} players", flush=True)
        H = court_for(courts, video, frame)
        if not feet or H is None:
            continue
        if last != (video, frame):
            last, img = (video, frame), read_image(images[video, r["frame"]])
        height, width = img.shape[:2]
        cx, cy, h = body(feet, H, up_vector(H, width, height))
        z = SIZE / (1.6 * h)
        M = np.array([[z, 0, SIZE / 2 - cx * z], [0, z, SIZE / 2 - cy * z]])
        other = find(cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC))
        done += 1
        if other is None:
            found.append((math.inf, math.inf, r, f"{TAG}: MediaPipe does not find this player"))
            continue
        d = gap(feet, [((u - M[0, 2]) / z, (v - M[1, 2]) / z) for u, v in other])
        if d / h > limit:
            found.append((d / h, d, r, f"{TAG}: feet differ by {d:.0f} pixels"))
    return sorted(found, key=lambda f: -f[0]), done


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Cross-check foot labels with a second model")
    ap.add_argument("--labels", default=DATA / "labels.csv", help="label file to check")
    ap.add_argument("--limit", type=float, default=0.10, help="allowed gap, as a fraction of the person's height in the image")
    ap.add_argument("--add", action="store_true", help="add the result to data/labels_to_review.csv")
    args = ap.parse_args()
    images = {(r["video"], r["frame"]): DATA / r["image"] for r in read_csv(DATA / "court_images.csv")}
    rows = read_csv(args.labels)
    found, done = check(rows, images, load_courts(DATA / "court_points.csv"), load_model(), args.limit)
    out = DATA / "wip" / "crosscheck_feet.csv"
    write_csv(out, ["video", "frame", "side", "gap_over_height", "gap_pixels", "reason"],
              [[r["video"], r["frame"], r["side"], f"{k:.2f}", f"{d:.0f}", why] for k, d, r, why in found])
    print(f"Checked {done} players, {len(found)} to review. Wrote {out}")
    if args.add:
        todo = DATA / "labels_to_review.csv"
        old = [r for r in read_csv(todo) if not r["reason"].startswith(TAG)]
        write_csv(todo, ["video", "frame", "side", "reason"],
                  [*[[*r.values()] for r in old], *[[r["video"], r["frame"], r["side"], why] for *_, r, why in found]])
        print(f"Added to {todo}. Open tools/review_feet.html and choose the list \"Review first\".")


if __name__ == "__main__":
    main()
