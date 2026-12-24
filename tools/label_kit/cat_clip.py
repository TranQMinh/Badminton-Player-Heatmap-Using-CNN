"""Cắt clip và tách ảnh từ cuts.csv. Biên soạn cho: Trần Quang Minh - Meloncheo

Chạy:  python cat_clip.py cuts.csv
Ra:    raw/     video gốc tải về
       clips/   mỗi pha cầu một clip
       frames/  ảnh để label, tên <clip>_<số frame>.jpg
       videos.csv, splits.csv
"""
import csv, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

STEP = 15          # lấy 1 ảnh mỗi 15 frame (video 30 FPS: 2 ảnh mỗi giây)
MAX_HEIGHT = 1080
SPLITS = {"train", "val", "test"}


def run(*cmd):
    return subprocess.run([str(c) for c in cmd], check=True, text=True, stdout=subprocess.PIPE).stdout


def seconds(text):
    total = 0.0
    for part in text.strip().replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def read_cuts(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    rows = [r for r in rows if any(r.values())]
    errors, split_of = [], {}
    for i, r in enumerate(rows, 2):
        missing = [c for c in ("match", "link", "start", "end", "court_color", "split") if not r.get(c)]
        if missing:
            errors.append(f"dòng {i}: thiếu {', '.join(missing)}")
            continue
        if not (r["match"].isascii() and r["match"].isalnum()):
            errors.append(f"dòng {i}: match chỉ gồm chữ không dấu và số, ví dụ tran01")
        if r["split"] not in SPLITS:
            errors.append(f"dòng {i}: split phải là train, val hoặc test")
        if split_of.setdefault(r["match"], r["split"]) != r["split"]:
            errors.append(f"dòng {i}: trận {r['match']} nằm ở hai split khác nhau")
        try:
            if seconds(r["end"]) <= seconds(r["start"]):
                errors.append(f"dòng {i}: end phải lớn hơn start")
        except ValueError:
            errors.append(f"dòng {i}: start/end phải có dạng phút:giây, ví dụ 1:05")
    if errors:
        sys.exit("cuts.csv có lỗi, chưa cắt gì:\n  " + "\n  ".join(errors))
    return rows


def download(link, stem):
    if Path(link).is_file():
        return Path(link)
    found = [p for p in Path("raw").glob(stem + ".*") if p.suffix not in {".part", ".ytdl"}]
    if not found:
        run(sys.executable, "-m", "yt_dlp", "--no-playlist",
            "-f", f"bv*[height<={MAX_HEIGHT}][vcodec^=avc1]/bv*[height<={MAX_HEIGHT}]/b",
            "-o", f"raw/{stem}.%(ext)s", link)
        found = [p for p in Path("raw").glob(stem + ".*") if p.suffix not in {".part", ".ytdl"}]
    return found[0]


def probe(path):
    out = run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
              "stream=width,height,avg_frame_rate", "-of", "default=nw=1", path)
    info = dict(line.split("=", 1) for line in out.split())
    num, den = info["avg_frame_rate"].split("/")
    return int(info["width"]), int(info["height"]), round(int(num) / int(den), 3)


def extract(clip, name):
    if any(Path("frames").glob(name + "_*.jpg")):
        return
    tmp = Path("frames") / ("tmp_" + name)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    run("ffmpeg", "-v", "error", "-i", clip, "-vf", f"select=not(mod(n\\,{STEP}))",
        "-vsync", "vfr", "-q:v", "2", "-start_number", "0", tmp / "%06d.jpg")
    for p in sorted(tmp.glob("*.jpg")):
        p.replace(Path("frames") / f"{name}_{int(p.stem) * STEP:06d}.jpg")
    tmp.rmdir()


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def main():
    rows = read_cuts(sys.argv[1] if len(sys.argv) > 1 else "cuts.csv")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"Chưa cài {tool}. Xem mục cài đặt trong hướng dẫn.")
    for d in ("raw", "clips", "frames"):
        Path(d).mkdir(exist_ok=True)
    count, links, videos, splits = Counter(), {}, [], []
    for r in rows:
        match = r["match"]
        count[match] += 1
        name = f"{match}_c{count[match]:02d}"
        known = links.setdefault(match, [])
        if r["link"] not in known:
            known.append(r["link"])
        clip = Path("clips") / (name + ".mp4")
        if not clip.exists():
            raw = download(r["link"], f"{match}_{known.index(r['link']) + 1}")
            part = clip.with_suffix(".part.mp4")
            start = seconds(r["start"])
            run("ffmpeg", "-v", "error", "-y", "-ss", start, "-i", raw, "-t", seconds(r["end"]) - start,
                "-map", "0:v:0", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", part)
            part.replace(clip)
        extract(clip, name)
        w, h, fps = probe(clip)
        if abs(w / h - 16 / 9) > 0.02:
            print(f"  CHÚ Ý {name}: khung {w}x{h} không phải 16:9")
        videos.append([name, match, r["link"], r["court_color"], fps, w, h])
        splits.append([name, r["split"]])
        print(f"{name}: {len(list(Path('frames').glob(name + '_*.jpg')))} ảnh, {w}x{h}, {fps} FPS, {r['split']}")
    write_csv("videos.csv", ["video", "match", "link", "court_color", "fps", "width", "height"], videos)
    write_csv("splits.csv", ["video", "split"], splits)
    print("Xong. Mở label.html và chọn thư mục frames.")


if __name__ == "__main__":
    main()
