"""Convert Roboflow court point labels (COCO keypoints) to court_points.csv.

Prepared for: Trần Quang Minh – Meloncheo

Run from the repo root (needs only Python, nothing to install):
    python3 tools/convert_court.py

Reads   data/court_roboflow/CourtBadmintion.v8i.coco/train/_annotations.coco.json
Writes  data/court_points.csv   video,frame,point,u,v,visible         one row per point
        data/court_images.csv   video,frame,image,width,height,note   one row per image

u, v are pixels in the original image, measured from the top left corner. When resizing an image, scale by width and height
in court_images.csv. Points without a label: visible = 0, u and v are empty.
The script never overwrites a CSV that was edited by hand.
"""
import csv
import io
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN = "court_roboflow/CourtBadmintion.v8i.coco/train"

# Point names of keypoints 01..22. None marks the two net posts: not line intersections, and labeled about 4 pixels off.
NAMES = ["x1y1", "x2y1", "x3y1", "x4y1", "x5y1",
         "x1y2", "x5y2",
         "x1y3", "x3y3", "x5y3",
         None, None,
         "x1y4", "x3y4", "x5y4",
         "x1y5", "x5y5",
         "x1y6", "x2y6", "x3y6", "x4y6", "x5y6"]

# Same video under two names in the dataset: 7 frames match in both number and picture.
SAME_VIDEO = {"match_79": "match_44"}


def video_frame(file_name):
    """match_17_004590_jpg.rf.<hash>.jpg  ->  ("match_17", 4590, notes)"""
    name = re.sub(r"_jpg\.rf\.\w+\.jpg$", "", file_name)
    if m := re.fullmatch(r"(.+)_(\d+)", name):
        video, frame = m[1], int(m[2])
        if video in SAME_VIDEO:
            return SAME_VIDEO[video], frame, [f"originally named {video} but same video as {SAME_VIDEO[video]}"]
        return video, frame, []
    if m := re.fullmatch(r"(\w+)_-(\d+)-_png", name):
        return f"{m[1]}_{m[2]}", 0, ["single screenshot without a frame number, so 0 is used"]
    sys.exit(f"Cannot read video and frame from image name {file_name}")


def in_order(pts):
    """In the image: larger x must be further right, larger y must be lower."""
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
        if (video, frame) in images:  # one frame labeled twice: keep the first copy
            images[video, frame][-1].append(f"frame labeled twice: dropped {im['file_name']}")
            continue
        kp = label[im["id"]]
        pts = {n: kp[3 * i:3 * i + 2] for i, n in enumerate(NAMES) if n and kp[3 * i + 2] > 0}
        if not in_order(pts):
            pts = {f"x{6 - int(n[1])}{n[2:]}": p for n, p in pts.items()}
            note.append("original labels had left and right reversed: renamed x1 with x5 and x2 with x4")
            if not in_order(pts):
                sys.exit(f"Unusual point order, check by hand: {im['file_name']}")
        for n in filter(None, NAMES):
            points.append([video, frame, n, *pts.get(n, ["", ""]), int(n in pts)])
        images[video, frame] = [video, frame, f"{TRAIN}/{im['file_name']}", im["width"], im["height"], note]
    return points, list(images.values())


def by_video(row):
    """match_9 comes before match_10, then sort by frame number."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", row[0].lower())], row[1]


def write_csv(path, header, rows):
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows([header, *rows])
    new = text.getvalue().encode("utf-8")
    if path.exists() and path.read_bytes() != new:
        sys.exit(f"{path} has different content, possibly edited by hand. Rename that file and run again.")
    path.write_bytes(new)


def main():
    coco = json.loads((DATA / TRAIN / "_annotations.coco.json").read_text(encoding="utf-8"))
    points, images = convert(coco)
    points.sort(key=by_video)  # sort keeps the order of the 20 points within each image
    images.sort(key=by_video)
    write_csv(DATA / "court_points.csv", ["video", "frame", "point", "u", "v", "visible"], points)
    write_csv(DATA / "court_images.csv", ["video", "frame", "image", "width", "height", "note"],
              [[*r[:-1], "; ".join(r[-1])] for r in images])
    print(f"{len(coco['images'])} source images, kept {len(images)}, wrote {len(points)} rows to {DATA / 'court_points.csv'}")
    print("Images handled separately:")
    for video, frame, *_, note in images:
        if note:
            print(f"  {video} frame {frame}: {'; '.join(note)}")


if __name__ == "__main__":
    main()
