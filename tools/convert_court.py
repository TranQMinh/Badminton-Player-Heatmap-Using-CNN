"""Đổi nhãn điểm sân của Roboflow (COCO keypoints) sang court_points.csv.

Biên soạn cho: Trần Quang Minh – Meloncheo

Chạy từ thư mục gốc của project (chỉ cần Python, không cài thêm gì):
    python3 tools/convert_court.py

Đọc  data/court_roboflow/CourtBadmintion.v8i.coco/train/_annotations.coco.json
Ghi  data/court_points.csv   video,frame,point,u,v,visible         mỗi điểm một dòng
     data/court_images.csv   video,frame,image,width,height,note   mỗi ảnh một dòng

u, v là pixel trên ảnh gốc, tính từ góc trên bên trái. Đổi cỡ ảnh thì nhân theo width, height
trong court_images.csv. Điểm không có nhãn: visible = 0, u và v để trống.
Script không ghi đè file CSV đã bị sửa tay.
"""
import csv
import io
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = "court_roboflow/CourtBadmintion.v8i.coco/train"

# Tên điểm của keypoint 01..22. None là hai chân lưới: không phải giao điểm vạch sân, nhãn lệch khoảng 4 pixel.
NAMES = ["x1y1", "x2y1", "x3y1", "x4y1", "x5y1",
         "x1y2", "x5y2",
         "x1y3", "x3y3", "x5y3",
         None, None,
         "x1y4", "x3y4", "x5y4",
         "x1y5", "x5y5",
         "x1y6", "x2y6", "x3y6", "x4y6", "x5y6"]

# Cùng một video nhưng dataset đặt hai tên: 7 frame trùng cả số lẫn hình.
SAME_VIDEO = {"match_79": "match_44"}


def video_frame(file_name):
    """match_17_004590_jpg.rf.<mã>.jpg  ->  ("match_17", 4590, ghi chú)"""
    name = re.sub(r"_jpg\.rf\.\w+\.jpg$", "", file_name)
    if m := re.fullmatch(r"(.+)_(\d+)", name):
        video, frame = m[1], int(m[2])
        if video in SAME_VIDEO:
            return SAME_VIDEO[video], frame, [f"tên gốc {video} nhưng cùng video với {SAME_VIDEO[video]}"]
        return video, frame, []
    if m := re.fullmatch(r"(\w+)_-(\d+)-_png", name):
        return f"{m[1]}_{m[2]}", 0, ["ảnh chụp lẻ không có số frame nên ghi 0"]
    sys.exit(f"Không đọc được video và frame từ tên ảnh {file_name}")


def in_order(pts):
    """Trên ảnh: x lớn hơn phải nằm bên phải, y lớn hơn phải nằm phía dưới."""
    return all(
        (a[3] != b[3] or a[1] >= b[1] or pts[a][0] < pts[b][0])
        and (a[1] != b[1] or a[3] >= b[3] or pts[a][1] < pts[b][1])
        for a in pts for b in pts
    )


def convert(coco):
    label = {a["image_id"]: a["keypoints"] for a in coco["annotations"]}
    points, images = [], {}
    for im in sorted(coco["images"], key=lambda im: im["file_name"]):
        video, frame, note = video_frame(im["file_name"])
        if (video, frame) in images:  # một khung hình được label hai lần: giữ bản đầu
            images[video, frame][-1].append(f"khung hình được label 2 lần: bỏ {im['file_name']}")
            continue
        kp = label[im["id"]]
        pts = {n: kp[3 * i:3 * i + 2] for i, n in enumerate(NAMES) if n and kp[3 * i + 2] > 0}
        if not in_order(pts):
            pts = {f"x{6 - int(n[1])}{n[2:]}": p for n, p in pts.items()}
            note.append("nhãn gốc ngược trái/phải: đã đổi tên x1 với x5 và x2 với x4")
            if not in_order(pts):
                sys.exit(f"Thứ tự điểm bất thường, phải xem tay: {im['file_name']}")
        for n in filter(None, NAMES):
            points.append([video, frame, n, *pts.get(n, ["", ""]), int(n in pts)])
        images[video, frame] = [video, frame, f"{TRAIN}/{im['file_name']}", im["width"], im["height"], note]
    return points, list(images.values())


def by_video(row):
    """match_9 đứng trước match_10, rồi tới số frame."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", row[0].lower())], row[1]


def write_csv(path, header, rows):
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows([header, *rows])
    new = text.getvalue().encode("utf-8")
    if path.exists() and path.read_bytes() != new:
        sys.exit(f"{path} đang có nội dung khác, có thể là bản đã sửa tay. Đổi tên file đó rồi chạy lại.")
    path.write_bytes(new)


def main():
    coco = json.loads((DATA / TRAIN / "_annotations.coco.json").read_text(encoding="utf-8"))
    points, images = convert(coco)
    points.sort(key=by_video)  # sort giữ nguyên thứ tự 20 điểm trong mỗi ảnh
    images.sort(key=by_video)
    write_csv(DATA / "court_points.csv", ["video", "frame", "point", "u", "v", "visible"], points)
    write_csv(DATA / "court_images.csv", ["video", "frame", "image", "width", "height", "note"],
              [[*r[:-1], "; ".join(r[-1])] for r in images])
    print(f"{len(coco['images'])} ảnh gốc, giữ {len(images)} ảnh, ghi {len(points)} dòng vào {DATA / 'court_points.csv'}")
    print("Ảnh phải xử lý riêng:")
    for video, frame, *_, note in images:
        if note:
            print(f"  {video} frame {frame}: {'; '.join(note)}")


if __name__ == "__main__":
    main()
