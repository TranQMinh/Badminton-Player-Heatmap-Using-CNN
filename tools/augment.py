"""Data augmentation: create more images from the train images, with matching court and foot labels.

Prepared for: Trần Quang Minh – Meloncheo
The image operations come from the team's augment_dataset.py.

Install:  pip install opencv-python
Run from the repo root:
    python tools/augment.py --trial 30      try 30 images, writes to runs/augment_trial/ with previews that have the labels drawn
    python tools/augment.py                 process the whole train set, writes to data/
    python tools/augment.py --ops flip,court_color   run only some operations
    python tools/augment.py --images ../data         when court_roboflow/ is not inside data/

Reads   data/court_images.csv, court_points.csv, labels.csv, splits.csv
Writes  aug/<video>_<frame>_<op>.jpg, court_points_aug.csv, labels_aug.csv (columns: see data/README.md)

Every run rewrites both CSV files completely. When the original labels change, run it again: the same image and operation always
give the same result, because the random numbers are seeded with the image name. Renaming an operation therefore changes its images.

Operation         Image                                         Labels
blur, sharpen     blurred, sharpened                            unchanged
lighter, darker   brightness up, brightness down                unchanged
color             slight color shift of the whole image         unchanged
court_color       new floor color, the lines stay white         unchanged
flip              mirrored left to right                        new u = W - u; rename x1 with x5, x2 with x4; swap the feet
crop125, crop165  a window 1.25 or 1.65 times smaller,          new u = (u - x0) * s; points outside the image: visible = 0
                  scaled back up to the original size
occlusion         hides a few court points                      court points keep visible = 1; hidden feet: visible = 0

The occlusion operation pastes a person if there are transparent PNG files in data/people/ (no white court lines in the PNG).
Such images only get court labels, because the pasted person has feet without labels. Without PNG files it uses colored boxes.
"""
import argparse
import csv
import random
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from check_data import COLUMNS, read_csv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FLIP_X = {"1": "5", "2": "4", "3": "3", "4": "2", "5": "1"}
MIN_POINTS = 8  # a cropped image must keep at least this many court points
HUES = [0, 12, 22, 60, 105, 120, 140, 165]  # red, orange, yellow, green, blue, dark blue, purple, pink (OpenCV's 0-179 scale)


# ---------- Reading and writing images ----------
# imdecode, imencode instead of imread, imwrite because on Windows those cannot open paths with non-ASCII characters

def read_image(path, flag=cv2.IMREAD_COLOR):
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), flag)
    except (OSError, cv2.error):
        return None


def write_image(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError(f"cannot write {path}")
    buf.tofile(path)


# ---------- Changing labels ----------
# court: {point name: (u, v) or None}. feet: {side: [foot 1, foot 2]}, each foot is (u, v) or None

def order_feet(pair):
    """Foot 1 is the left foot in the image. If only one foot is visible, it takes the place of foot 1."""
    seen = sorted(p for p in pair if p)
    return seen + [None] * (2 - len(seen))


def flip_labels(court, feet, w):
    turn = lambda p: p and (w - p[0], p[1])
    return ({f"x{FLIP_X[n[1]]}{n[2:]}": turn(p) for n, p in court.items()},
            {s: order_feet([turn(p) for p in pair]) for s, pair in feet.items()})


def crop_labels(court, feet, box, w, h):
    x0, y0, cw, ch = box

    def move(p):
        if not p:
            return None
        u, v = (p[0] - x0) * w / cw, (p[1] - y0) * h / ch
        return (u, v) if 0 <= u < w and 0 <= v < h else None

    return ({n: move(p) for n, p in court.items()},
            {s: order_feet([move(p) for p in pair]) for s, pair in feet.items()})


def occlusion_labels(feet, covered):
    """covered(u, v) tells whether a point is hidden. Court points stay the same, so they are not handled here."""
    return {s: order_feet([None if p and covered(*p) else p for p in pair]) for s, pair in feet.items()}


# ---------- Changing images ----------
# Each operation takes (image, court, feet, rng) and returns (image, court, feet). feet = None: write no foot labels for this image

def blur(img, court, feet, rng):
    k = rng.choice([5, 9, 13])
    return cv2.GaussianBlur(img, (k, k), 0), court, feet


def sharpen(img, court, feet, rng):
    a = rng.uniform(1.0, 2.2)
    return cv2.addWeighted(img, 1 + a, cv2.GaussianBlur(img, (0, 0), 2.0), -a, 0), court, feet


def shift_hsv(img, hue=0.0, sat=1.0, val=1.0):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32))
    hsv = cv2.merge([(h + hue) % 180, np.clip(s * sat, 0, 255), np.clip(v * val, 0, 255)])
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def lighter(img, court, feet, rng):
    return shift_hsv(img, val=rng.uniform(1.25, 1.65)), court, feet


def darker(img, court, feet, rng):
    return shift_hsv(img, val=rng.uniform(0.35, 0.72)), court, feet


def color(img, court, feet, rng):
    return shift_hsv(img, hue=rng.uniform(-12, 12), sat=rng.uniform(0.8, 1.25)), court, feet


def hue_gap(a, b):
    d = np.abs(np.asarray(a, np.float32) - b) % 180
    return np.minimum(d, 180 - d)


def court_color(img, court, feet, rng):
    """Find the main floor color inside the court points, then recolor areas of that color connected to the court."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    inside = np.zeros(h.shape, np.uint8)
    hull = cv2.convexHull(np.float32([p for p in court.values() if p]))
    cv2.fillConvexPoly(inside, hull.astype(np.int32), 1)
    colored = (s >= 35) & (v >= 35)
    pick = (inside == 1) & colored
    if pick.sum() < 0.4 * inside.sum():
        return None  # gray court: there is no color to change
    main = int(np.bincount(h[pick], minlength=180).argmax())
    same = ((hue_gap(h, main) <= 14) & (s >= 15) & (v >= 35)).astype(np.uint8)  # 15: includes floor areas washed out by lights
    same = cv2.morphologyEx(same, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, part = cv2.connectedComponents(same)
    touch = np.bincount(part[inside == 1], minlength=count) > 0.01 * inside.sum()
    touch[0] = False
    mask = cv2.GaussianBlur(touch[part].astype(np.float32), (5, 5), 0)[..., None]
    target = rng.choice([t for t in HUES if hue_gap(t, main) >= 25])
    new = hsv.copy()
    new[..., 0] = target
    new[..., 1] = np.clip(s * rng.uniform(0.8, 1.15), 0, 255).astype(np.uint8)  # white lines have low s, so they stay white
    new = cv2.cvtColor(new, cv2.COLOR_HSV2BGR)
    return (new * mask + img * (1 - mask)).round().astype(np.uint8), court, feet


def flip(img, court, feet, rng):
    return cv2.flip(img, 1), *flip_labels(court, feet, img.shape[1])


def crop(zoom):
    def run(img, court, feet, rng):
        h, w = img.shape[:2]
        cw, ch = round(w / zoom), round(h / zoom)
        for _ in range(50):
            x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
            new_court, new_feet = crop_labels(court, feet, (x0, y0, cw, ch), w, h)
            if sum(p is not None for p in new_court.values()) >= MIN_POINTS:
                return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR), new_court, new_feet
        return None
    return run


def occlusion(img, court, feet, rng):
    h, w = img.shape[:2]
    out, people = img.copy(), sorted((DATA / "people").glob("*.png"))
    if people:
        person = read_image(rng.choice(people), cv2.IMREAD_UNCHANGED)
        if person is None or person.ndim != 3 or person.shape[2] != 4:
            raise SystemExit("Images in data/people/ must be PNG files with a transparent background (4 channels)")
        ph = round(h * rng.uniform(0.2, 0.35))
        pw = min(w, max(1, round(person.shape[1] * ph / person.shape[0])))
        person = cv2.resize(person, (pw, ph), interpolation=cv2.INTER_AREA)
        u, v = rng.choice([p for p in court.values() if p])
        x, y = min(max(int(u - pw / 2), 0), w - pw), min(max(int(v - ph * 0.8), 0), h - ph)
        a = person[..., 3:].astype(np.float32) / 255
        out[y:y + ph, x:x + pw] = (person[..., :3] * a + out[y:y + ph, x:x + pw] * (1 - a)).round().astype(np.uint8)
        return out, court, None
    hidden = np.zeros((h, w), bool)
    for u, v in rng.sample([p for p in court.values() if p], 3):
        bw, bh = round(w * rng.uniform(0.03, 0.07)), round(h * rng.uniform(0.06, 0.14))
        x, y = max(int(u) - rng.randint(0, bw), 0), max(int(v) - rng.randint(0, bh), 0)
        out[y:y + bh, x:x + bw] = [rng.randint(20, 170) for _ in range(3)]
        hidden[y:y + bh, x:x + bw] = True
    covered = lambda u, v: hidden[min(int(v), h - 1), min(int(u), w - 1)]
    return out, court, occlusion_labels(feet, covered)


OPS = {"blur": blur, "sharpen": sharpen, "lighter": lighter, "darker": darker, "color": color, "court_color": court_color,
       "flip": flip, "crop125": crop(1.25), "crop165": crop(1.65), "occlusion": occlusion}


# ---------- Reading and writing labels ----------

def point(u, v, visible):
    return (float(u), float(v)) if visible == "1" else None


def cells(p):
    return [round(p[0], 3), round(p[1], 3), 1] if p else ["", "", 0]


def load(data):
    """Returns the list of train images and the labels by (video, frame)."""
    table = {n: read_csv(data / n, COLUMNS[n]) for n in ("splits.csv", "court_images.csv", "court_points.csv", "labels.csv")}
    train = {r["video"] for r in table["splits.csv"] if r["split"] == "train"}
    court, feet = defaultdict(dict), defaultdict(dict)
    for r in table["court_points.csv"]:
        court[r["video"], r["frame"]][r["point"]] = point(r["u"], r["v"], r["visible"])
    for r in table["labels.csv"]:
        pair = [point(r["u" + i], r["v" + i], r["visible" + i]) for i in "12"]
        feet[r["video"], r["frame"]][r["side"]] = (pair, r["airborne"], r["source"])
    images = [r for r in table["court_images.csv"] if r["video"] in train and (r["video"], r["frame"]) in court]
    return images, court, feet


def one_per_video(images, n):
    """n images, spread over as many videos as possible."""
    rng, groups = random.Random(0), defaultdict(list)
    for r in images:
        groups[r["video"]].append(r)
    for g in groups.values():
        rng.shuffle(g)
    names, picked = sorted(groups), []
    rng.shuffle(names)
    while len(picked) < min(n, len(images)):
        picked += [groups[v].pop() for v in names if groups[v]][:n - len(picked)]
    return picked


def draw(img, court, feet, title):
    """Small image with labels drawn: red dots are court points, blue is foot 1, yellow is foot 2."""
    h, w = img.shape[:2]
    z = min(480 / w, 270 / h)
    img = cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    for name, p in court.items():
        if p:
            at = (int(p[0] * z), int(p[1] * z))
            cv2.circle(img, at, 3, (0, 0, 255), -1)
            if name in ("x1y1", "x5y1", "x1y6", "x5y6"):
                cv2.putText(img, name, (min(max(at[0] - 18, 2), 430), max(at[1] - 6, 12)), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    for pair in (feet or {}).values():
        for p, bgr in zip(pair, ((255, 80, 0), (0, 220, 255))):
            if p:
                cv2.circle(img, (int(p[0] * z), int(p[1] * z)), 4, bgr, -1)
    box = np.full((296, 480, 3), 30, np.uint8)
    box[26:26 + img.shape[0], :img.shape[1]] = img
    cv2.putText(box, title, (6, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return box


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Augment the train images, see the top of this file for usage")
    ap.add_argument("--trial", type=int, metavar="N", help="try N images, writes to runs/augment_trial/")
    ap.add_argument("--ops", default=",".join(OPS), help="operations, separated by commas")
    ap.add_argument("--images", type=Path, default=DATA, help="folder that contains court_roboflow/ and raw/")
    args = ap.parse_args()
    ops = [p.strip() for p in args.ops.split(",")]
    if bad := [p for p in ops if p not in OPS]:
        ap.error(f"unknown operation {', '.join(bad)}. Choose from: {', '.join(OPS)}")

    images, court, feet = load(DATA)
    if args.trial:
        images = one_per_video(images, args.trial)
    out = ROOT / "runs" / "augment_trial" if args.trial else DATA
    (out / "aug").mkdir(parents=True, exist_ok=True)
    court_rows, feet_rows, missing, skipped, sheets = [], [], [], defaultdict(int), 0

    for i, r in enumerate(images, 1):
        key = r["video"], r["frame"]
        img = read_image(args.images / r["image"])
        if img is None:
            missing.append(r["image"])
            continue
        if (img.shape[1], img.shape[0]) != (int(r["width"]), int(r["height"])):
            raise SystemExit(f"{r['image']}: image size differs from court_images.csv, the labels would be off")
        pairs = {s: pair for s, (pair, _, _) in feet.get(key, {}).items()}
        view = [draw(img, court[key], pairs, f"{key[0]} {key[1]}: original")]
        for op in ops:
            name = f"aug/{key[0]}_{key[1]}_{op}.jpg"
            done = OPS[op](img, court[key], pairs, random.Random(zlib.crc32(name.encode())))
            if done is None:
                skipped[op] += 1
                continue
            new, new_court, new_feet = done
            write_image(out / name, new)
            court_rows += [[name, *key, p, *cells(new_court[p])] for p in sorted(new_court)]
            for side, pair in (new_feet or {}).items():
                _, airborne, source = feet[key][side]
                feet_rows.append([name, *key, side, *cells(pair[0]), *cells(pair[1]), airborne, source])
            if args.trial:
                view.append(draw(new, new_court, new_feet, op))
        if args.trial:
            view += [np.full_like(view[0], 30)] * (-len(view) % 4)
            (out / "preview").mkdir(exist_ok=True)
            write_image(out / "preview" / f"{key[0]}_{key[1]}.jpg", np.vstack([np.hstack(view[j:j + 4]) for j in range(0, len(view), 4)]))
            sheets += 1
        if i % 100 == 0:
            print(f"{i}/{len(images)} source images")

    if missing:
        print(f"Cannot open {len(missing)} images, for example {args.images / missing[0]}")
        if len(missing) == len(images):
            raise SystemExit("No source images yet: unzip data_court.zip, or give the folder with --images")
    for name, rows in (("court_points_aug.csv", court_rows), ("labels_aug.csv", feet_rows)):
        with open(out / name, "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([COLUMNS[name], *rows])
    for op, n in skipped.items():
        print(f"Operation {op}: skipped {n} images (court has no color, or the crop keeps too few points)")
    print(f"{len(images) - len(missing)} source images, created {len({r[0] for r in court_rows})} new images with court labels, "
          f"{len({r[0] for r in feet_rows})} of them also have foot labels. Written to {out}")
    if sheets:
        print(f"Open {out / 'preview'} to see the labels drawn on the images")


if __name__ == "__main__":
    main()
