"""Cut clips and extract images from cuts.csv. Prepared for: Trần Quang Minh - Meloncheo

Run:     python cut_clips.py cuts.csv
Output:  raw/     downloaded source videos
         clips/   one clip per rally
         frames/  images to label, named <clip>_<frame number>.jpg
         videos.csv, splits.csv
"""
import csv, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

STEP = 15          # take 1 image every 15 frames (30 FPS video: 2 images per second)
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
            errors.append(f"line {i}: missing {', '.join(missing)}")
            continue
        if not (r["match"].isascii() and r["match"].isalnum()):
            errors.append(f"line {i}: match may only use plain letters and digits, for example match01")
        if r["split"] not in SPLITS:
            errors.append(f"line {i}: split must be train, val or test")
        if split_of.setdefault(r["match"], r["split"]) != r["split"]:
            errors.append(f"line {i}: match {r['match']} is in two different splits")
        try:
            if seconds(r["end"]) <= seconds(r["start"]):
                errors.append(f"line {i}: end must be after start")
        except ValueError:
            errors.append(f"line {i}: start/end must look like minutes:seconds, for example 1:05")
    if errors:
        sys.exit("cuts.csv has errors, nothing was cut:\n  " + "\n  ".join(errors))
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
            sys.exit(f"{tool} is not installed. See docs/data_workflow.md, section 6.")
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
            print(f"  NOTE {name}: frame size {w}x{h} is not 16:9")
        videos.append([name, match, r["link"], r["court_color"], fps, w, h])
        splits.append([name, r["split"]])
        print(f"{name}: {len(list(Path('frames').glob(name + '_*.jpg')))} images, {w}x{h}, {fps} FPS, {r['split']}")
    write_csv("videos.csv", ["video", "match", "link", "court_color", "fps", "width", "height"], videos)
    write_csv("splits.csv", ["video", "split"], splits)
    print("Done. Open label.html and choose the frames folder.")


if __name__ == "__main__":
    main()
