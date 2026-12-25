"""Label both feet of every player automatically and write labels.csv. For labeling ONLY, never used by the final program.

Prepared for: Trần Quang Minh – Meloncheo

Install:  pip install -r requirements-label.txt      (not requirements.txt)
Run from the repo root:
    python tools/autolabel.py --new        only label images in data/raw/ that have no labels yet, writes data/wip/labels_new.csv
    python tools/autolabel.py --out data/wip/labels_auto.csv      relabel every image from scratch, to compare with the corrected version

Reads   data/court_images.csv, data/court_points.csv
Writes  data/labels.csv            2 rows per image (near, far), source = auto. The 11 columns are explained in data/README.md
        data/labels_to_review.csv  video,frame,side,reason     images the model is unsure about, a person must look at them
        data/autolabel_pose.jsonl  YOLO skeletons of every image, so a second run does not detect again

Steps for each image:
    1. Court points -> homography H (metres -> pixels).
    2. YOLO-pose finds people; take both ankles.
    3. The ankle is about 9 cm above the sole: lower each foot to the floor using the perspective of that image.
       The foot on the left of the image is foot 1, the one on the right is foot 2.
    4. Convert to metres and keep people standing on the court. y > 6.7 m is near, y < 6.7 m is far.
    5. If nobody is found in one half, crop that half, zoom in and search again, then widen the search area beyond the court.
       Still nobody: write visible = 0 for both feet and flag the image for review.
Labels all three splits (train, val, test); every row gets source = auto. Skips doubles images and the images in SKIP.
airborne is always 0: a single image is not enough for the script to know that the feet left the floor. The reviewer must fix it.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
XS = [0, 0.46, 3.05, 5.64, 6.10]
YS = [0, 0.76, 4.72, 8.68, 12.64, 13.40]
NET_Y = 6.70
ANKLE_HEIGHT = 0.09      # metres, from the sole to the ankle joint
SIDE_MARGIN = 0.7        # metres, players may step outside the sidelines
END_MARGIN = 1.8         # metres, beyond the back line (including jumps, which push the point further away)
MIN_BOX = 0.40           # confidence of the person box
WEAK_BOX = 0.20          # used only when nobody in that half reaches MIN_BOX, and always flagged for review
MIN_ANKLE = 0.50         # below this the foot counts as not visible
WIDE_SIDE, WIDE_END = 1.7, 2.5  # metres, wider area used when nobody is on court (picking up the shuttle, jump smash at the back)
WIDE_ANKLE = 0.90        # in the wider area both feet must be clearly visible, so a seated umpire is not picked by mistake
MIXED = "other_"         # compilation videos with both singles and doubles: decide per image, not per video
MIN_GAP = 0.10           # metres; if the feet are closer than this, the model may have put both points on one foot
L_ANKLE, R_ANKLE = 15, 16
# Checked by eye: breaks during a match, with floor moppers or an umpire on court and a player missing
SKIP = {("match_176", 3822), ("match_176", 36719)}
# Checked by eye: the model picked a floor mopper; the number is the player's rank by confidence (counting from 0)
PICK = {("match_176", 15149, "near"): 1}
LABEL_COLUMNS = ["video", "frame", "side", "u1", "v1", "visible1", "u2", "v2", "visible2", "airborne", "source"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_image(path):
    """imdecode instead of imread, because imread on Windows cannot open paths with non-ASCII characters."""
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def load_courts(path):
    """{video: {frame: H}}, H maps (x, y) in metres on the court floor to pixels."""
    pts = defaultdict(lambda: defaultdict(list))
    for r in read_csv(path):
        if r["visible"] == "1":
            i, j = int(r["point"][1]) - 1, int(r["point"][3]) - 1
            pts[r["video"]][int(r["frame"])].append((XS[i], YS[j], float(r["u"]), float(r["v"])))
    courts = defaultdict(dict)
    for video, frames in pts.items():
        for frame, p in frames.items():
            p = np.array(p)
            if len(p) >= 4:
                H, _ = cv2.findHomography(p[:, :2], p[:, 2:])
                if H is not None:
                    courts[video][frame] = H
    return courts


def court_for(courts, video, frame):
    """Court points of that exact frame; if the clip was labeled only once, use that frame for the whole clip."""
    frames = courts.get(video, {})
    if frame in frames:
        return frames[frame]
    return next(iter(frames.values())) if len(frames) == 1 else None


def project(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[:2] / p[2]


def up_vector(H, width, height):
    """Third column of the camera matrix: 1 metre straight up, at the same scale as H.

    Assumes the optical centre is the image centre and pixels are square, so the focal length f follows from H:
    the court's x and y axes are perpendicular and have equal length.
    """
    C = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]])
    G = C @ H
    G = G / np.linalg.norm(G)
    a, b = G[:, 0], G[:, 1]
    # two equations for 1/f^2, solved by least squares
    A = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
    B = np.array([-a[2] * b[2], b[2] ** 2 - a[2] ** 2])
    w = (A @ B) / (A @ A)
    f = 1 / np.sqrt(w) if w > 0 else 1.5 * width
    K_inv = np.diag([1 / f, 1 / f, 1.0])
    r1, r2 = K_inv @ a, K_inv @ b
    r3 = np.cross(r1, r2) / np.sqrt(np.linalg.norm(r1) * np.linalg.norm(r2))
    up = np.linalg.inv(C) @ np.diag([f, f, 1.0]) @ r3
    scale = np.linalg.norm(C @ H)
    up = up * scale
    # pick the direction that points up in the image
    base = H @ np.array([3.05, NET_Y, 1.0])
    lifted = base + up
    if lifted[1] / lifted[2] > base[1] / base[2]:
        up = -up
    return up


def ground(H, up, u, v, h):
    """Image point (u, v) lying h metres above the floor -> (x, y) in metres of the spot directly below it."""
    M = np.column_stack([H[:, 0], H[:, 1], H[:, 2] + up * h])
    p = np.linalg.solve(M, np.array([u, v, 1.0]))
    return p[:2] / p[2]


def crop_box(H, up, width, height):
    """Image region that holds the court and a jumping player, so the far player covers more pixels when fed to YOLO."""
    pts = [project(H, x, y) for x in (-1.5, 7.6) for y in (-1.5, 14.9)]
    for x in (-1.5, 7.6):
        p = H @ np.array([x, -1.5, 1.0]) + up * 3.5
        pts.append(p[:2] / p[2])
    pts = np.array(pts)
    x0, y0 = np.floor(np.clip(pts.min(0), 0, [width, height])).astype(int)
    x1, y1 = np.ceil(np.clip(pts.max(0), 0, [width, height])).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def list_images(args, courts):
    if args.frames:
        found = []
        for p in sorted(Path(args.frames).iterdir()):
            if m := re.fullmatch(r"(.+)_(\d+)\.(jpe?g|png)", p.name, re.I):
                found.append((m[1], int(m[2]), p))
    else:
        found = [(r["video"], int(r["frame"]), DATA / r["image"]) for r in read_csv(args.images)]
    ready = [f for f in found if court_for(courts, f[0], f[1]) is not None]
    if len(ready) < len(found):
        print(f"Skipped {len(found) - len(ready)} images without court points.")
    return ready


def half_box(H, up, side, width, height):
    """Image region of one court half, tall enough to hold a player, used when searching again for a missed person."""
    y0, y1 = (-END_MARGIN, 7.5) if side == "far" else (6.0, 13.4 + END_MARGIN)
    pts = [project(H, x, y) for x in (-SIDE_MARGIN, 6.1 + SIDE_MARGIN) for y in (y0, y1)]
    for x in (-SIDE_MARGIN, 6.1 + SIDE_MARGIN):
        p = H @ np.array([x, y0, 1.0]) + up * 3
        pts.append(p[:2] / p[2])
    pts = np.clip(pts, 0, [width, height])
    return *map(int, pts.min(0)), *map(int, pts.max(0))


def find_people(model, img, box, conf):
    """People inside the box region, with coordinates in the original image."""
    x0, y0, x1, y1 = box
    r = model.predict(img[y0:y1, x0:x1], imgsz=1280, conf=conf, verbose=False)[0]
    if not len(r.boxes):
        return []
    return [{"conf": round(conf, 3),
             "box": [round(b[0] + x0, 1), round(b[1] + y0, 1), round(b[2] + x0, 1), round(b[3] + y0, 1)],
             "kp": [[round(a + x0, 1), round(b_ + y0, 1), round(c, 3)] for a, b_, c in kp]}
            for b, conf, kp in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.keypoints.data.tolist())]


def load_model(name):
    from ultralytics import YOLO  # imported only when needed, so a run from the cache does not require it
    return YOLO(name, task="pose")


def detect(images, courts, cache_path, model_name):
    """Run YOLO-pose on images that are not in the cache. Each cache line is one image."""
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            cache[d["video"], d["frame"]] = d
    todo = [f for f in images if (f[0], f[1]) not in cache]
    if not todo:
        return cache
    model = load_model(model_name)
    with open(cache_path, "a", encoding="utf-8") as out:
        for n, (video, frame, path) in enumerate(todo, 1):
            img = read_image(path)
            if img is None:
                print(f"Cannot open {path}")
                continue
            h, w = img.shape[:2]
            H = court_for(courts, video, frame)
            people = find_people(model, img, crop_box(H, up_vector(H, w, h), w, h), WEAK_BOX)
            d = {"video": video, "frame": frame, "width": w, "height": h, "people": people}
            cache[video, frame] = d
            out.write(json.dumps(d) + "\n")
            out.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"  YOLO {n}/{len(todo)}", flush=True)
    return cache


def detect_again(images, courts, cache, found, doubles, cache_path, model_name):
    """Search again on a zoomed crop, in halves where nobody was found. Results are appended to the cache: later lines win."""
    todo = [(f, [s for s in ("near", "far") if not found[f[0], f[1]][s]]) for f in images
            if (f[0], f[1]) in found and (f[0], f[1]) not in doubles | SKIP and "again" not in cache[f[0], f[1]]]
    todo = [t for t in todo if t[1]]
    if not todo:
        return
    model = load_model(model_name)
    with open(cache_path, "a", encoding="utf-8") as out:
        for (video, frame, path), sides in todo:
            d, H = cache[video, frame], court_for(courts, video, frame)
            up, img = up_vector(H, d["width"], d["height"]), read_image(path)
            d["again"] = {s: find_people(model, img, half_box(H, up, s, d["width"], d["height"]), WEAK_BOX) for s in sides}
            out.write(json.dumps(d) + "\n")
            found[video, frame] = players(d, H)


def locate(person, H, up):
    """Position of one person: x, y in metres and u, v in pixels of the midpoint (to pick the player); feet holds the visible feet (for the labels)."""
    (lu, lv, lc), (ru, rv, rc) = person["kp"][L_ANKLE], person["kp"][R_ANKLE]
    seen = min(lc, rc) >= MIN_ANKLE
    if seen:
        x, y = ground(H, up, (lu + ru) / 2, (lv + rv) / 2, ANKLE_HEIGHT)
    else:  # both feet not visible: use the bottom of the box only to know which half the person is in
        x0, _, x1, y1 = person["box"]
        x, y = ground(H, up, (x0 + x1) / 2, y1, 0)
    u, v = project(H, x, y)
    ground_xy = [ground(H, up, a, b, ANKLE_HEIGHT) for a, b, c in (person["kp"][L_ANKLE], person["kp"][R_ANKLE]) if c >= MIN_ANKLE]
    feet = sorted(tuple(project(H, *q)) for q in ground_xy)  # sorted by u: left first, right second
    gap = float(np.hypot(*(ground_xy[0] - ground_xy[1]))) if seen else None
    return {"feet": feet, "gap": gap, "x": x, "y": y, "u": u, "v": v, "seen": seen, "ankle": min(lc, rc), "conf": person["conf"], "box": person["box"]}


def on_court(p, side_margin=SIDE_MARGIN, end_margin=END_MARGIN):
    return -side_margin <= p["x"] <= 6.1 + side_margin and -end_margin <= p["y"] <= 13.4 + end_margin


def half(p):
    return "near" if p["y"] > NET_Y else "far"


def players(d, H):
    """{"near": [...], "far": [...]}: everyone standing on court, most confident first."""
    up = up_vector(H, d["width"], d["height"])
    everyone = [locate(person, H, up) for person in d["people"]]
    again = d.get("again", {})
    sides = {}
    for s in ("near", "far"):
        found = [p for p in everyone if on_court(p) and half(p) == s]
        if not found and s in again:
            extra = [locate(person, H, up) for person in again[s]]
            found = [p for p in extra if on_court(p) and half(p) == s] or [
                p for p in extra if on_court(p, WIDE_SIDE, WIDE_END) and half(p) == s and p["ankle"] >= WIDE_ANKLE]
            for p in found:
                p["again"] = True
        found.sort(key=lambda p: -p["conf"])
        sides[s] = [p for p in found if p["conf"] >= MIN_BOX] or found[:1]
    for s, other in (("near", "far"), ("far", "near")):
        if s in again and not sides[s] and len(sides[other]) == 2:  # a raised foot close to the net shifts y into the other half
            p = min(sides[other], key=lambda p: abs(p["y"] - NET_Y))
            if abs(p["y"] - NET_Y) < 1:
                sides[other].remove(p)
                sides[s] = [{**p, "again": True}]
    return sides


def doubles_images(found):
    """Doubles images: the video has two or more people in the same half in at least 1/3 of its images."""
    group = {k: k if k[0].startswith(MIXED) else k[0] for k in found}
    votes = defaultdict(list)
    for k, sides in found.items():
        votes[group[k]].append(max(len(sides["near"]), len(sides["far"])) >= 2)
    return {k for k in found if sum(votes[group[k]]) >= len(votes[group[k]]) / 3}


def inside(p, box):
    return box[0] <= p["u"] <= box[2] and box[1] <= p["v"] <= box[3]


def choose(sides):
    """Pick one person per half (None if nobody). Returns (both players, list of (side, reason) to review)."""
    pick, doubts = {s: sides[s][0] if sides[s] else None for s in ("near", "far")}, []
    for s, p in pick.items():
        if p is None:
            doubts.append((s, "model did not find this player, both feet are written as hidden"))
            continue
        if p.get("again"):
            doubts.append((s, "model missed this player at first and had to search again"))
        if len(sides[s]) > 1:
            doubts.append((s, f"{len(sides[s])} people in this half, model picked the clearest one"))
        if p["conf"] < MIN_BOX:
            doubts.append((s, "model is not sure this is a player"))
        if not p["seen"]:
            doubts.append((s, "model does not see both feet"))
        elif p["ankle"] < 0.9:
            doubts.append((s, "model is not sure about the foot position"))
        if p["seen"] and p["gap"] < MIN_GAP:
            doubts.append((s, "the two points almost coincide, model may have put both on one foot"))
        if p["y"] < -0.8 or p["y"] > 14.2:
            doubts.append((s, "point is far beyond the back line, player may be jumping"))
    if pick["near"] and pick["far"] and pick["far"]["seen"] and inside(pick["far"], pick["near"]["box"]):
        doubts.append(("far", "feet are behind the near player, may be hidden"))
    return pick, doubts


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Label both feet of every player automatically, write labels.csv")
    ap.add_argument("--images", default=DATA / "court_images.csv", help="list of images")
    ap.add_argument("--frames", help="image folder made by cut_clips.py, instead of --images")
    ap.add_argument("--points", default=DATA / "court_points.csv", help="court points")
    ap.add_argument("--out", default=DATA / "labels.csv")
    ap.add_argument("--model", default="yolo26x-pose.pt", help="use yolo26m-pose.pt on a slow machine")
    ap.add_argument("--new", action="store_true", help="only label images in data/raw/ that have no row in data/labels.csv")
    args = ap.parse_args()
    out = DATA / "wip" / "labels_new.csv" if args.new else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        sys.exit(f"{out} already exists and may contain manual corrections, so it is not overwritten. Rename it or use --out.")

    cache_path = out.with_name("autolabel_pose.jsonl")
    courts = load_courts(args.points)
    images = list_images(args, courts)
    if args.new:
        have = {(r["video"], int(r["frame"])) for r in read_csv(DATA / "labels.csv")}
        images = [f for f in images if f[2].parent == DATA / "raw" and (f[0], f[1]) not in have]
        if not images:
            sys.exit("No new images. They must be in data/raw/, listed in court_images.csv, and their clip must have court points.")
    cache = detect(images, courts, cache_path, args.model)
    found = {(v, f): players(cache[v, f], court_for(courts, v, f)) for v, f, _ in images if (v, f) in cache}
    doubles = doubles_images(found)
    detect_again(images, courts, cache, found, doubles, cache_path, args.model)

    labels, review, count = [], [], Counter()
    for (video, frame), sides in found.items():
        if (video, frame) in doubles:
            count["doubles"] += 1
            continue
        if (video, frame) in SKIP:
            count["skipped as breaks in play"] += 1
            continue
        for s in sides:
            if n := PICK.get((video, frame, s)):
                sides[s] = [sides[s][n]]
        pick, doubts = choose(sides)
        review += [[video, frame, s, why] for s, why in doubts]
        count["labeled"] += 1
        for s, p in pick.items():
            feet = [[f"{round(u, 1):g}", f"{round(v, 1):g}", 1] for u, v in (p["feet"] if p else [])]
            feet += [["", "", 0]] * (2 - len(feet))
            labels.append([video, frame, s, *feet[0], *feet[1], 0, "auto"])
    write_csv(out, LABEL_COLUMNS, labels)
    todo = out.with_name(out.stem + "_to_review.csv")
    if args.new:  # append to the shared list so that review_feet.html shows them
        todo = DATA / "labels_to_review.csv"
        new = {(v, str(f)) for v, f, _ in images}
        review = [[*r.values()] for r in read_csv(todo) if (r["video"], r["frame"]) not in new] + review
    write_csv(todo, ["video", "frame", "side", "reason"], review)
    print(f"{len(found)} images: " + ", ".join(f"{n} {k}" for k, n in count.items()))
    print(f"Videos with skipped doubles images: {', '.join(sorted({v for v, _ in doubles})) or 'none'}")
    print(f"Wrote {len(labels)} rows to {out}")
    print(f"Wrote {len({(r[0], r[1]) for r in review})} images to review to {todo}")


if __name__ == "__main__":
    main()
