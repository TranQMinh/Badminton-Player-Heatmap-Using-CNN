"""Check data, notebooks and code before opening a pull request.

Prepared for: Trần Quang Minh – Meloncheo

Run from the repo root (needs only Python, nothing to install):
    python tools/check_data.py

ERROR      must be fixed before opening a pull request
WARNING    read it and decide yourself
"""
import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = {
    "splits.csv": ["video", "split"],
    "court_images.csv": ["video", "frame", "image", "width", "height", "note"],
    "court_points.csv": ["video", "frame", "point", "u", "v", "visible"],
    "labels.csv": ["video", "frame", "side", "u1", "v1", "visible1", "u2", "v2", "visible2", "airborne", "source"],
    "court_points_aug.csv": ["image", "video", "frame", "point", "u", "v", "visible"],
    "labels_aug.csv": ["image", "video", "frame", "side", "u1", "v1", "visible1", "u2", "v2", "visible2", "airborne", "source"],
}
OLD_LABELS = ["side", "u", "v", "visible", "airborne", "source"]  # old format: one midpoint per player
OPTIONAL = {"court_points_aug.csv", "labels_aug.csv"}
POINTS = ["x1y1", "x2y1", "x3y1", "x4y1", "x5y1", "x1y2", "x5y2", "x1y3", "x3y3", "x5y3",
          "x1y4", "x3y4", "x5y4", "x1y5", "x5y5", "x1y6", "x2y6", "x3y6", "x4y6", "x5y6"]
NOTEBOOK = re.compile(r"[a-z]+_\d{2}_[a-z0-9_]+\.ipynb")
SECRET = re.compile(r"ghp_\w{20,}|github_pat_\w{20,}|hf_\w{20,}|AIza[\w-]{30,}|api_key\s*=\s*\\?[\"'](?!API_KEY)\w{12,}")
BANNED = re.compile(r"^\s*(?:import|from)\s+(?:ultralytics|mediapipe|mmpose|mmdet|detectron2)\b"
                    r"|pretrained\s*=\s*True|weights\s*=\s*[\"'](?:imagenet|DEFAULT)|_Weights\.", re.M | re.I)
MB = 1024 * 1024


class BadFile(Exception):
    """The CSV file is too broken to keep reading."""


def read_csv(path, columns=None):
    """Read a CSV into a list of dicts. Raises BadFile if Excel or git damaged the file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise BadFile("not UTF-8, usually because it was saved with Excel. Restore the old version with git, then edit with the tools in tools/")
    if re.search(r"^(<{7}|={7}|>{7})", text, re.M):
        raise BadFile("still has git conflict markers (<<<<<<<, =======, >>>>>>>)")
    if text.startswith("\ufeff"):
        raise BadFile("starts with a BOM character written by Excel. Restore the old version with git, then edit with the tools in tools/")
    lines = text.splitlines()
    if not lines:
        raise BadFile("empty file")
    if ";" in lines[0] or "\t" in lines[0]:
        raise BadFile("columns are separated by ; or tab instead of commas, written by Excel")
    rows = list(csv.reader(lines))
    head = rows[0]
    if columns and "side" in columns and head[-6:] == OLD_LABELS:
        raise BadFile("this is the old format with one midpoint per player. The new format has two feet (u1, v1, u2, v2). Do not delete this file, tell Minh")
    if columns and head != columns:
        raise BadFile(f"columns must be {','.join(columns)} but are {','.join(head)}")
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(head):
            raise BadFile(f"line {i} has {len(r)} columns instead of {len(head)}. Decimals must use a point, not a comma")
    return [dict(zip(head, r)) for r in rows[1:]]


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def add(self, where, problems, warn=False):
        """problems lists examples of the same kind of issue: print the count and the first 3."""
        if problems:
            more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
            (self.warnings if warn else self.errors).append(f"{where}: " + "; ".join(problems[:3]) + more)


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def check_splits(rows, rep):
    split = {}
    rep.add("splits.csv", [f"video {v} has {n} rows" for v, n in Counter(r["video"] for r in rows).items() if n > 1])
    rep.add("splits.csv", [f"{r['video']}: split is '{r['split']}', must be train, val or test"
                           for r in rows if r["split"] not in ("train", "val", "test")])
    same = defaultdict(set)
    for r in rows:
        split[r["video"]] = r["split"]
        same[r["video"].lower()].add(r["video"])
    rep.add("splits.csv", [f"{', '.join(sorted(s))} differ only in upper and lower case" for s in same.values() if len(s) > 1])
    match = defaultdict(set)  # match01_c01 and match01_c02 are two clips of match01
    for v, s in split.items():
        if m := re.fullmatch(r"(.+)_c\d+", v):
            match[m[1]].add(s)
    rep.add("splits.csv", [f"match {m} is in both {' and '.join(sorted(s))}" for m, s in match.items() if len(s) > 1])
    return split


def check_images(rows, split, data, rep):
    name = "court_images.csv"
    rep.add(name, [f"{v} frame {f} has {n} rows" for (v, f), n in Counter((r["video"], r["frame"]) for r in rows).items() if n > 1])
    rep.add(name, sorted({f"video {r['video']} is not in splits.csv" for r in rows if r["video"] not in split}))
    bad = [r for r in rows if not (r["width"].isdigit() and r["height"].isdigit() and r["frame"].isdigit())]
    rep.add(name, [f"{r['video']} frame {r['frame']}: frame, width and height must be integers" for r in bad])
    folders = {r["image"].split("/")[0] for r in rows}
    here = {f for f in folders if (data / f).is_dir()}  # skip folders whose images are not downloaded
    rep.add(name, [f"image {r['image']} not found" for r in rows if r["image"].split("/")[0] in here and not (data / r["image"]).is_file()])
    return {(r["video"], r["frame"]): (int(r["width"]), int(r["height"])) for r in rows if r not in bad}


def check_point(at, u, v, visible, size, value):
    """Returns (u, v) if the point is visible and valid. size is None when the image size is unknown."""
    x, y = number(u), number(v)
    if visible == "1":
        if x is None or y is None:
            value.append(f"{at}: visible = 1 but u, v are not numbers")
            return None
        if x < 0 or y < 0 or (size and (x > size[0] or y > size[1])):
            value.append(f"{at}: point ({u}, {v}) is outside the image")
        return x, y
    if visible != "0":
        value.append(f"{at}: visible must be 0 or 1")
    elif u or v:
        value.append(f"{at}: visible = 0 requires empty u, v")
    return None


def check_labels(name, rows, kind, split, size, rep):
    """kind is 'point' (court points) or 'side' (two feet). Used for both original and augmented labels."""
    aug = name.endswith("_aug.csv")
    value, order, group, seen = [], [], defaultdict(dict), Counter()
    for r in rows:
        at = f"{r['image'] if aug else r['video'] + ' frame ' + r['frame']} {r[kind]}"
        key = r["image"] if aug else (r["video"], r["frame"])
        seen[key, r[kind]] += 1
        wh = None if aug else size.get((r["video"], r["frame"]))
        if kind == "point":
            if p := check_point(at, r["u"], r["v"], r["visible"], wh, value):
                group[key][r[kind]] = p
            continue
        feet = [check_point(f"{at} foot {i}", r["u" + i], r["v" + i], r["visible" + i], wh, value) for i in "12"]
        if feet[0] and feet[1] and feet[0][0] > feet[1][0]:
            order.append(f"{at}: u1 is larger than u2. Foot 1 must be the left foot in the image; when flipping an image, swap the two feet")
        if r["visible1"] == "0" and r["visible2"] == "1":
            order.append(f"{at}: if only one foot is visible, write it to u1, v1")
        if both := [p for p in feet if p]:
            group[key][r[kind]] = tuple(sum(c) / len(both) for c in zip(*both))
    rep.add(name, value)
    rep.add(name, order)
    rep.add(name, [f"{k if aug else ' frame '.join(k)} {p} has {n} rows" for (k, p), n in seen.items() if n > 1])
    rep.add(name, sorted({f"video {r['video']} is not in splits.csv" for r in rows if r["video"] not in split}))
    have = defaultdict(set)
    for (k, p) in seen:
        have[k].add(p)
    show = (lambda k: k) if aug else " frame ".join
    if kind == "point":
        rep.add(name, sorted({f"unknown point name '{p}'" for s in have.values() for p in s if not re.fullmatch(r"x[1-5]y[1-6]", p)}))
        rep.add(name, [f"{show(k)} is missing {', '.join(p for p in POINTS if p not in s)}" for k, s in have.items() if set(POINTS) - s], warn=True)
        wrong = [k for k, g in group.items() for y in "123456"
                 if f"x1y{y}" in g and f"x5y{y}" in g and g[f"x1y{y}"][0] >= g[f"x5y{y}"][0]]
        rep.add(name, [f"{show(k)}: x1 is to the right of x5. When flipping an image, rename x1 with x5 and x2 with x4" for k in dict.fromkeys(wrong)])
        rep.add(name, [f"{show(k)}: only {len(g)} points visible, a homography needs at least 4" for k, g in group.items() if len(g) < 4], warn=True)
    else:
        rep.add(name, [f"{show(k)} must have exactly 2 rows, near and far" for k, s in have.items() if s != {"near", "far"}])
        rep.add(name, [f"{r['video']} frame {r['frame']}: airborne must be 0 or 1" for r in rows if r["airborne"] not in ("0", "1")])
        rep.add(name, [f"{r['video']} frame {r['frame']}: source must be auto or manual" for r in rows if r["source"] not in ("auto", "manual")])
        rep.add(name, [f"{show(k)}: near player is higher in the image than the far player" for k, g in group.items()
                       if len(g) == 2 and g["near"][1] <= g["far"][1]])
        if not aug:
            auto = {(r["video"], r["frame"]) for r in rows if split.get(r["video"]) == "test" and r["source"] == "auto"}
            rep.add(name, [f"{len(auto)} test images have machine labels (source = auto). The report must say so"] if auto else [], warn=True)


def check_aug(name, rows, split, data, rep):
    leak = sorted({f"{r['video']} ({split[r['video']]})" for r in rows if split.get(r["video"]) in ("val", "test")})
    rep.add(name, [f"video {v} is not in train. Only train images may be augmented" for v in leak])
    images = dict.fromkeys(r["image"] for r in rows)
    rep.add(name, [f"'{i}' must start with aug/ and use only plain letters, digits, _ - . /" for i in images if not re.fullmatch(r"aug/[\w./-]+", i, re.A)])
    if (data / "aug").is_dir():
        rep.add(name, [f"image {i} not found" for i in images if not (data / i).is_file()])


def check_data(data, rep):
    tables = {}
    for name, columns in COLUMNS.items():
        path = data / name
        if not path.is_file():
            if name not in OPTIONAL:
                rep.add(name, ["missing from data/"])
            continue
        try:
            tables[name] = read_csv(path, columns)
        except BadFile as e:
            rep.add(name, [str(e)])
    if "splits.csv" not in tables or "court_images.csv" not in tables:
        return tables
    split = check_splits(tables["splits.csv"], rep)
    size = check_images(tables["court_images.csv"], split, data, rep)
    for name, rows in tables.items():
        if name.startswith("court_points"):
            check_labels(name, rows, "point", split, size, rep)
        elif name.startswith("labels"):
            check_labels(name, rows, "side", split, size, rep)
        if name in OPTIONAL:
            check_aug(name, rows, split, data, rep)
        elif name in ("court_points.csv", "labels.csv"):
            lost = {(r["video"], r["frame"]) for r in rows} - set(size)
            rep.add(name, [f"{v} frame {f} is not in court_images.csv" for v, f in sorted(lost)])
    return tables


def check_notebooks(root, rep):
    for path in sorted((root / "notebooks").rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        name, text = path.relative_to(root).as_posix(), path.read_text(encoding="utf-8", errors="replace")
        try:
            cells = json.loads(text)["cells"]
        except (ValueError, KeyError):
            rep.add(name, ["broken file, usually from a conflict. Restore the notebook owner's version"])
            continue
        if path.parent.name in ("court", "foot") and not NOTEBOOK.fullmatch(path.name):
            rep.add(name, ["name must look like <name>_<number>_<task>.ipynb, for example minh_01_baseline_cnn.ipynb"])
        if len(text) > 5 * MB:
            rep.add(name, [f"is {len(text) / MB:.0f} MB. Remove images from the outputs, keep it under 5 MB"])
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        if SECRET.search(text):
            rep.add(name, ["contains a secret (token, api key). Remove it from the notebook and revoke it where it was issued"])
        if m := BANNED.search(code):
            rep.add(name, [f"uses a ready-made model: {m[0].strip()}"])
        if any(o.get("output_type") == "error" for c in cells for o in c.get("outputs", [])):
            rep.add(name, ["has a cell that ended in an error. Use Restart and run all"], warn=True)


def check_code(root, rep):
    for path in [root / "run.py", *sorted((root / "src").rglob("*.py"))]:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            name = path.relative_to(root).as_posix()
            if m := BANNED.search(text):
                rep.add(name, [f"uses a ready-made model: {m[0].strip()}"])
            if SECRET.search(text):
                rep.add(name, ["contains a secret (token, api key)"])


def check_conflicts(root, rep):
    """CSVs and notebooks are covered above; this looks at code and documents."""
    files = [p for p in root.rglob("*") if p.suffix in (".md", ".py", ".txt") and not {".venv", "venv", "data", "runs"} & set(p.relative_to(root).parts[:1])]
    rep.add("conflict", [f"{p.relative_to(root).as_posix()} still has <<<<<<< or >>>>>>>" for p in sorted(files)
                         if re.search(r"^(<{7}|>{7}) ", p.read_text(encoding="utf-8", errors="replace"), re.M)])


def check_big_files(root, rep):
    """Files git will upload. GitHub rejects files over 100 MB."""
    try:
        out = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", "-z"],
                             cwd=root, capture_output=True, check=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return
    sizes = [(p, (root / p).stat().st_size / MB) for p in out.split("\0") if p and (root / p).is_file()]
    rep.add("large files", [f"{p} ({s:.0f} MB)" for p, s in sizes if s > 50])
    rep.add("images or videos outside docs/", [p for p, _ in sizes
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".mp4", ".mkv", ".zip")) and not p.startswith("docs/")], warn=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # cmd on Windows cannot print every character by default
    rep = Report()
    tables = check_data(ROOT / "data", rep)
    check_notebooks(ROOT, rep)
    check_code(ROOT, rep)
    check_conflicts(ROOT, rep)
    check_big_files(ROOT, rep)
    for name, rows in tables.items():
        print(f"{name}: {len(rows)} rows")
    for title, found in (("WARNING", rep.warnings), ("ERROR", rep.errors)):
        for line in found:
            print(f"{title}  {line}")
    print(f"\n{len(rep.errors)} errors, {len(rep.warnings)} warnings." + ("" if rep.errors else " Ready for a pull request."))
    sys.exit(bool(rep.errors))


if __name__ == "__main__":
    main()
