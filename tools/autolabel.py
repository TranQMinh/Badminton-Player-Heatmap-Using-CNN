"""Tự gán hai bàn chân của mỗi VĐV, ghi ra labels.csv. CHỈ dùng để làm nhãn train/val.

Biên soạn cho: Trần Quang Minh – Meloncheo

Cài:   pip install ultralytics            (requirements-label.txt, không phải requirements.txt)
Chạy từ thư mục gốc của project:
    python3 tools/autolabel.py
    python3 tools/autolabel.py --frames frames --points court_points_yen.csv --out labels_auto.csv

Đọc  data/court_images.csv, data/court_points.csv, data/splits.csv (nếu có)
Ghi  data/labels.csv          mỗi ảnh 2 dòng (near, far), source = auto. Ý nghĩa 11 cột: xem data/README.md
     data/labels_can_xem.csv  video,frame,side,reason                        ảnh máy không chắc, người phải xem
     data/autolabel_pose.jsonl  khung xương YOLO của từng ảnh, để chạy lại không phải detect lại

Các bước cho mỗi ảnh:
    1. Điểm sân -> homography H (mét -> pixel).
    2. YOLO-pose tìm người, lấy hai mắt cá chân.
    3. Mắt cá cao hơn đế giày khoảng 9 cm: hạ từng bàn chân xuống mặt sân theo phối cảnh của chính ảnh đó.
       Bàn chân nằm bên trái trên ảnh là chân 1, bên phải là chân 2.
    4. Đổi ra mét, giữ người đứng trong sân. y > 6,7 m là near, y < 6,7 m là far.
Ảnh đánh đôi, ảnh thiếu người và video thuộc tập test không được ghi vào labels.csv.
airborne luôn ghi 0: một ảnh đơn không đủ để máy biết chân đã rời sàn. Người xem phải sửa.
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
ANKLE_HEIGHT = 0.09      # mét, từ đế giày tới khớp mắt cá
SIDE_MARGIN = 0.7        # mét, VĐV được bước ra ngoài biên dọc
END_MARGIN = 1.8         # mét, ra ngoài biên cuối (kể cả lúc nhảy làm điểm bị đẩy ra xa)
MIN_BOX = 0.40           # độ tin cậy của khung người
WEAK_BOX = 0.20          # chỉ dùng khi nửa sân đó không có ai đạt MIN_BOX, và luôn báo cần xem
MIN_ANKLE = 0.50         # dưới mức này coi như không thấy chân
MIXED = "other_"         # video ghép từ nhiều trận, có cả đơn lẫn đôi: xét từng ảnh, không xét cả video
MIN_GAP = 0.10           # mét, hai chân gần hơn mức này thì có thể máy đặt cả hai điểm lên một chân
L_ANKLE, R_ANKLE = 15, 16
LABEL_COLUMNS = ["video", "frame", "side", "u1", "v1", "visible1", "u2", "v2", "visible2", "airborne", "source"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_courts(path):
    """{video: {frame: H}}, H đổi (x, y) mét trên mặt sân ra pixel."""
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
    """Điểm sân của đúng frame đó; nếu clip chỉ chấm sân một lần thì dùng chung cho cả clip."""
    frames = courts.get(video, {})
    if frame in frames:
        return frames[frame]
    return next(iter(frames.values())) if len(frames) == 1 else None


def project(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[:2] / p[2]


def up_vector(H, width, height):
    """Cột thứ ba của ma trận camera: 1 mét thẳng đứng, cùng thang với H.

    Giả sử tâm quang học ở giữa ảnh và pixel vuông, nên tiêu cự f tính được từ H:
    hai trục x, y của sân vuông góc và dài bằng nhau.
    """
    C = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]])
    G = C @ H
    G = G / np.linalg.norm(G)
    a, b = G[:, 0], G[:, 1]
    # hai phương trình cho 1/f^2, giải bình phương tối thiểu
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
    # chọn chiều hướng lên trên ảnh
    base = H @ np.array([3.05, NET_Y, 1.0])
    lifted = base + up
    if lifted[1] / lifted[2] > base[1] / base[2]:
        up = -up
    return up


def ground(H, up, u, v, h):
    """Điểm ảnh (u, v) nằm cao h mét so với mặt sân -> (x, y) mét của chân đường vuông góc xuống sân."""
    M = np.column_stack([H[:, 0], H[:, 1], H[:, 2] + up * h])
    p = np.linalg.solve(M, np.array([u, v, 1.0]))
    return p[:2] / p[2]


def crop_box(H, up, width, height):
    """Vùng ảnh chứa sân và VĐV đang nhảy, để người xa chiếm nhiều pixel hơn khi đưa vào YOLO."""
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
    splits = DATA / "splits.csv" if args.splits is None else Path(args.splits)
    test = {r["video"] for r in read_csv(splits) if r["split"] == "test"} if splits.is_file() else set()
    keep = [f for f in found if f[0] not in test]
    if len(keep) < len(found):
        print(f"Bỏ {len(found) - len(keep)} ảnh thuộc tập test: tập test phải chấm tay.")
    ready = [f for f in keep if court_for(courts, f[0], f[1]) is not None]
    if len(ready) < len(keep):
        print(f"Bỏ {len(keep) - len(ready)} ảnh chưa có điểm sân.")
    return ready


def detect(images, courts, cache_path, model_name):
    """Chạy YOLO-pose cho ảnh chưa có trong cache. Mỗi dòng cache là một ảnh."""
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            cache[d["video"], d["frame"]] = d
    todo = [f for f in images if (f[0], f[1]) not in cache]
    if not todo:
        return cache
    from ultralytics import YOLO  # chỉ import khi cần, để chạy lại từ cache không phải cài
    model = YOLO(model_name, task="pose")
    with open(cache_path, "a", encoding="utf-8") as out:
        for n, (video, frame, path) in enumerate(todo, 1):
            img = cv2.imread(str(path))
            if img is None:
                print(f"Không mở được {path}")
                continue
            h, w = img.shape[:2]
            H = court_for(courts, video, frame)
            x0, y0, x1, y1 = crop_box(H, up_vector(H, w, h), w, h)
            r = model.predict(img[y0:y1, x0:x1], imgsz=1280, conf=WEAK_BOX, verbose=False)[0]
            people = []
            if len(r.boxes):
                for box, conf, kp in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.keypoints.data.tolist()):
                    people.append({
                        "conf": round(conf, 3),
                        "box": [round(box[0] + x0, 1), round(box[1] + y0, 1), round(box[2] + x0, 1), round(box[3] + y0, 1)],
                        "kp": [[round(a + x0, 1), round(b + y0, 1), round(c, 3)] for a, b, c in kp]})
            d = {"video": video, "frame": frame, "width": w, "height": h, "people": people}
            cache[video, frame] = d
            out.write(json.dumps(d) + "\n")
            out.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"  YOLO {n}/{len(todo)}", flush=True)
    return cache


def locate(person, H, up):
    """Vị trí một người: x, y mét và u, v pixel của điểm giữa (để chọn người), feet là các bàn chân máy thấy (để ghi nhãn)."""
    (lu, lv, lc), (ru, rv, rc) = person["kp"][L_ANKLE], person["kp"][R_ANKLE]
    seen = min(lc, rc) >= MIN_ANKLE
    if seen:
        x, y = ground(H, up, (lu + ru) / 2, (lv + rv) / 2, ANKLE_HEIGHT)
    else:  # không thấy đủ hai chân: chỉ dùng đáy khung người để biết đứng nửa sân nào
        x0, _, x1, y1 = person["box"]
        x, y = ground(H, up, (x0 + x1) / 2, y1, 0)
    u, v = project(H, x, y)
    ground_xy = [ground(H, up, a, b, ANKLE_HEIGHT) for a, b, c in (person["kp"][L_ANKLE], person["kp"][R_ANKLE]) if c >= MIN_ANKLE]
    feet = sorted(tuple(project(H, *q)) for q in ground_xy)  # xếp theo u: trái trước, phải sau
    gap = float(np.hypot(*(ground_xy[0] - ground_xy[1]))) if seen else None
    return {"feet": feet, "gap": gap, "x": x, "y": y, "u": u, "v": v, "seen": seen, "ankle": min(lc, rc), "conf": person["conf"], "box": person["box"]}


def players(d, H):
    """{"near": [...], "far": [...]}: mọi người đứng trong sân, chắc nhất đứng đầu."""
    up = up_vector(H, d["width"], d["height"])
    sides = {"near": [], "far": []}
    for person in d["people"]:
        p = locate(person, H, up)
        if -SIDE_MARGIN <= p["x"] <= 6.1 + SIDE_MARGIN and -END_MARGIN <= p["y"] <= 13.4 + END_MARGIN:
            sides["near" if p["y"] > NET_Y else "far"].append(p)
    for s, found in sides.items():
        found.sort(key=lambda p: -p["conf"])
        sides[s] = [p for p in found if p["conf"] >= MIN_BOX] or found[:1]
    return sides


def doubles_images(found):
    """Ảnh đánh đôi: thuộc video có ít nhất 1/3 số ảnh thấy hai người trở lên trong cùng một nửa sân."""
    group = {k: k if k[0].startswith(MIXED) else k[0] for k in found}
    votes = defaultdict(list)
    for k, sides in found.items():
        votes[group[k]].append(max(len(sides["near"]), len(sides["far"])) >= 2)
    return {k for k in found if sum(votes[group[k]]) >= len(votes[group[k]]) / 3}


def inside(p, box):
    return box[0] <= p["u"] <= box[2] and box[1] <= p["v"] <= box[3]


def choose(sides):
    """Chọn một người mỗi nửa sân. Trả về (hai người hoặc None, danh sách (side, lý do) cần xem)."""
    missing = [s for s in ("near", "far") if not sides[s]]
    if missing:
        return None, [(s, "máy không thấy người này, ảnh chưa có trong labels.csv") for s in missing]
    pick, doubts = {s: sides[s][0] for s in ("near", "far")}, []
    for s, p in pick.items():
        if len(sides[s]) > 1:
            doubts.append((s, f"có {len(sides[s])} người ở nửa sân này, máy chọn người rõ nhất"))
        if p["conf"] < MIN_BOX:
            doubts.append((s, "máy không chắc đây là vận động viên"))
        if not p["seen"]:
            doubts.append((s, "máy không thấy đủ hai bàn chân"))
        elif p["ankle"] < 0.9:
            doubts.append((s, "máy không chắc vị trí chân"))
        if p["seen"] and p["gap"] < MIN_GAP:
            doubts.append((s, "hai điểm gần như trùng nhau, có thể máy đặt cả hai lên một bàn chân"))
        if p["y"] < -0.8 or p["y"] > 14.2:
            doubts.append((s, "điểm nằm xa ngoài biên cuối, có thể đang nhảy"))
    if pick["far"]["seen"] and inside(pick["far"], pick["near"]["box"]):
        doubts.append(("far", "chân nằm sau người gần, có thể bị che"))
    return pick, doubts


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])


def main():
    ap = argparse.ArgumentParser(description="Tự gán hai bàn chân của mỗi VĐV, ghi labels.csv")
    ap.add_argument("--images", default=DATA / "court_images.csv", help="danh sách ảnh")
    ap.add_argument("--frames", help="thư mục ảnh từ cat_clip.py, thay cho --images")
    ap.add_argument("--points", default=DATA / "court_points.csv", help="điểm sân")
    ap.add_argument("--splits", help="mặc định data/splits.csv; video thuộc test bị bỏ qua")
    ap.add_argument("--out", default=DATA / "labels.csv")
    ap.add_argument("--model", default="yolo26x-pose.pt", help="máy yếu thì dùng yolo26m-pose.pt")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} đã có, có thể là bản đã sửa tay nên không ghi đè. Đổi tên file đó hoặc dùng --out.")

    courts = load_courts(args.points)
    images = list_images(args, courts)
    cache = detect(images, courts, out.with_name("autolabel_pose.jsonl"), args.model)
    found = {(v, f): players(cache[v, f], court_for(courts, v, f)) for v, f, _ in images if (v, f) in cache}
    doubles = doubles_images(found)

    labels, review, count = [], [], Counter()
    for (video, frame), sides in found.items():
        if (video, frame) in doubles:
            count["đánh đôi"] += 1
            continue
        pick, doubts = choose(sides)
        review += [[video, frame, s, why] for s, why in doubts]
        if pick is None:
            count["thiếu người"] += 1
            continue
        count["có nhãn"] += 1
        for s, p in pick.items():
            feet = [[f"{round(u, 1):g}", f"{round(v, 1):g}", 1] for u, v in p["feet"]]
            feet += [["", "", 0]] * (2 - len(feet))
            labels.append([video, frame, s, *feet[0], *feet[1], 0, "auto"])
    write_csv(out, LABEL_COLUMNS, labels)
    todo = out.with_name(out.stem + "_can_xem.csv")
    write_csv(todo, ["video", "frame", "side", "reason"], review)
    print(f"{len(found)} ảnh: " + ", ".join(f"{n} {k}" for k, n in count.items()))
    print(f"Video có ảnh đánh đôi bị bỏ: {', '.join(sorted({v for v, _ in doubles})) or 'không có'}")
    print(f"Ghi {len(labels)} dòng vào {out}")
    print(f"Ghi {len({(r[0], r[1]) for r in review})} ảnh cần xem vào {todo}")


if __name__ == "__main__":
    main()
