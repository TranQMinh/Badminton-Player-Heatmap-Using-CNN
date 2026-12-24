"""Kiểm tra data, notebook và code trước khi mở pull request.

Biên soạn cho: Trần Quang Minh – Meloncheo

Chạy từ thư mục gốc của repo (chỉ cần Python, không cài thêm gì):
    python tools/kiem_tra.py

LỖI        phải sửa xong mới mở pull request
CẢNH BÁO   đọc và tự quyết định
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
OLD_LABELS = ["side", "u", "v", "visible", "airborne", "source"]  # dạng cũ: một điểm giữa cho mỗi người
OPTIONAL = {"court_points_aug.csv", "labels_aug.csv"}
POINTS = ["x1y1", "x2y1", "x3y1", "x4y1", "x5y1", "x1y2", "x5y2", "x1y3", "x3y3", "x5y3",
          "x1y4", "x3y4", "x5y4", "x1y5", "x5y5", "x1y6", "x2y6", "x3y6", "x4y6", "x5y6"]
NOTEBOOK = re.compile(r"[a-z]+_\d{2}_[a-z0-9_]+\.ipynb")
SECRET = re.compile(r"ghp_\w{20,}|github_pat_\w{20,}|hf_\w{20,}|AIza[\w-]{30,}|api_key\s*=\s*\\?[\"'](?!API_KEY)\w{12,}")
BANNED = re.compile(r"^\s*(?:import|from)\s+(?:ultralytics|mediapipe|mmpose|mmdet|detectron2)\b"
                    r"|pretrained\s*=\s*True|weights\s*=\s*[\"'](?:imagenet|DEFAULT)|_Weights\.", re.M | re.I)
MB = 1024 * 1024


class BadFile(Exception):
    """File CSV hỏng tới mức không đọc tiếp được."""


def read_csv(path, columns=None):
    """Đọc CSV thành danh sách dict. Báo BadFile nếu file bị Excel hoặc git làm hỏng."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise BadFile("không phải UTF-8, thường do lưu bằng Excel. Lấy lại bản cũ bằng git rồi sửa bằng công cụ trong tools/")
    if re.search(r"^(<{7}|={7}|>{7})", text, re.M):
        raise BadFile("còn dấu conflict của git (<<<<<<<, =======, >>>>>>>)")
    if text.startswith("\ufeff"):
        raise BadFile("có ký tự BOM ở đầu, do Excel ghi. Lấy lại bản cũ bằng git rồi sửa bằng công cụ trong tools/")
    lines = text.splitlines()
    if not lines:
        raise BadFile("file rỗng")
    if ";" in lines[0] or "\t" in lines[0]:
        raise BadFile("các cột ngăn bằng ; hoặc tab thay vì dấu phẩy, do Excel ghi")
    rows = list(csv.reader(lines))
    head = rows[0]
    if columns and "side" in columns and head[-6:] == OLD_LABELS:
        raise BadFile("đây là dạng cũ, một điểm giữa cho mỗi người. Dạng mới có hai bàn chân (u1, v1, u2, v2). Đừng xóa file này, báo Minh")
    if columns and head != columns:
        raise BadFile(f"cột phải là {','.join(columns)} nhưng đang là {','.join(head)}")
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(head):
            raise BadFile(f"dòng {i} có {len(r)} cột thay vì {len(head)}. Số thập phân phải dùng dấu chấm, không dùng dấu phẩy")
    return [dict(zip(head, r)) for r in rows[1:]]


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def add(self, where, problems, warn=False):
        """problems là danh sách ví dụ của cùng một loại lỗi: in số lượng và 3 ví dụ đầu."""
        if problems:
            more = f" (và {len(problems) - 3} chỗ khác)" if len(problems) > 3 else ""
            (self.warnings if warn else self.errors).append(f"{where}: " + "; ".join(problems[:3]) + more)


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def check_splits(rows, rep):
    split = {}
    rep.add("splits.csv", [f"video {v} có {n} dòng" for v, n in Counter(r["video"] for r in rows).items() if n > 1])
    rep.add("splits.csv", [f"{r['video']}: split là '{r['split']}', phải là train, val hoặc test"
                           for r in rows if r["split"] not in ("train", "val", "test")])
    same = defaultdict(set)
    for r in rows:
        split[r["video"]] = r["split"]
        same[r["video"].lower()].add(r["video"])
    rep.add("splits.csv", [f"{', '.join(sorted(s))} chỉ khác nhau chữ hoa, chữ thường" for s in same.values() if len(s) > 1])
    match = defaultdict(set)  # tran01_c01, tran01_c02 là hai clip của trận tran01
    for v, s in split.items():
        if m := re.fullmatch(r"(.+)_c\d+", v):
            match[m[1]].add(s)
    rep.add("splits.csv", [f"trận {m} nằm ở cả {' và '.join(sorted(s))}" for m, s in match.items() if len(s) > 1])
    return split


def check_images(rows, split, data, rep):
    name = "court_images.csv"
    rep.add(name, [f"{v} frame {f} có {n} dòng" for (v, f), n in Counter((r["video"], r["frame"]) for r in rows).items() if n > 1])
    rep.add(name, sorted({f"video {r['video']} chưa có trong splits.csv" for r in rows if r["video"] not in split}))
    bad = [r for r in rows if not (r["width"].isdigit() and r["height"].isdigit() and r["frame"].isdigit())]
    rep.add(name, [f"{r['video']} frame {r['frame']}: frame, width, height phải là số nguyên" for r in bad])
    folders = {r["image"].split("/")[0] for r in rows}
    here = {f for f in folders if (data / f).is_dir()}  # chưa tải ảnh thì bỏ qua
    rep.add(name, [f"không thấy ảnh {r['image']}" for r in rows if r["image"].split("/")[0] in here and not (data / r["image"]).is_file()])
    return {(r["video"], r["frame"]): (int(r["width"]), int(r["height"])) for r in rows if r not in bad}


def check_point(at, u, v, visible, size, value):
    """Trả về (u, v) nếu điểm thấy được và hợp lệ. size là None khi không biết cỡ ảnh."""
    x, y = number(u), number(v)
    if visible == "1":
        if x is None or y is None:
            value.append(f"{at}: visible = 1 nhưng u, v không phải số")
            return None
        if x < 0 or y < 0 or (size and (x > size[0] or y > size[1])):
            value.append(f"{at}: điểm ({u}; {v}) nằm ngoài ảnh")
        return x, y
    if visible != "0":
        value.append(f"{at}: visible phải là 0 hoặc 1")
    elif u or v:
        value.append(f"{at}: visible = 0 thì u, v phải để trống")
    return None


def check_labels(name, rows, kind, split, size, rep):
    """kind là 'point' (điểm sân) hoặc 'side' (hai bàn chân). Dùng chung cho nhãn gốc và nhãn làm giàu."""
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
        feet = [check_point(f"{at} chân {i}", r["u" + i], r["v" + i], r["visible" + i], wh, value) for i in "12"]
        if feet[0] and feet[1] and feet[0][0] > feet[1][0]:
            order.append(f"{at}: u1 lớn hơn u2. Chân 1 phải là chân bên trái trên ảnh, lật ảnh thì phải đổi chỗ hai chân")
        if r["visible1"] == "0" and r["visible2"] == "1":
            order.append(f"{at}: chỉ thấy một chân thì ghi vào u1, v1")
        if both := [p for p in feet if p]:
            group[key][r[kind]] = tuple(sum(c) / len(both) for c in zip(*both))
    rep.add(name, value)
    rep.add(name, order)
    rep.add(name, [f"{k if aug else ' frame '.join(k)} {p} có {n} dòng" for (k, p), n in seen.items() if n > 1])
    rep.add(name, sorted({f"video {r['video']} chưa có trong splits.csv" for r in rows if r["video"] not in split}))
    have = defaultdict(set)
    for (k, p) in seen:
        have[k].add(p)
    show = (lambda k: k) if aug else " frame ".join
    if kind == "point":
        rep.add(name, sorted({f"tên điểm lạ '{p}'" for s in have.values() for p in s if not re.fullmatch(r"x[1-5]y[1-6]", p)}))
        rep.add(name, [f"{show(k)} thiếu {', '.join(p for p in POINTS if p not in s)}" for k, s in have.items() if set(POINTS) - s], warn=True)
        wrong = [k for k, g in group.items() for y in "123456"
                 if f"x1y{y}" in g and f"x5y{y}" in g and g[f"x1y{y}"][0] >= g[f"x5y{y}"][0]]
        rep.add(name, [f"{show(k)}: x1 nằm bên phải x5. Lật ảnh thì phải đổi tên x1 với x5, x2 với x4" for k in dict.fromkeys(wrong)])
        rep.add(name, [f"{show(k)}: chỉ thấy {len(g)} điểm, cần ít nhất 4 để tính homography" for k, g in group.items() if len(g) < 4], warn=True)
    else:
        rep.add(name, [f"{show(k)} phải có đúng 2 dòng near và far" for k, s in have.items() if s != {"near", "far"}])
        rep.add(name, [f"{r['video']} frame {r['frame']}: airborne phải là 0 hoặc 1" for r in rows if r["airborne"] not in ("0", "1")])
        rep.add(name, [f"{r['video']} frame {r['frame']}: source phải là auto hoặc manual" for r in rows if r["source"] not in ("auto", "manual")])
        rep.add(name, [f"{show(k)}: người near nằm cao hơn người far trên ảnh" for k, g in group.items()
                       if len(g) == 2 and g["near"][1] <= g["far"][1]])
        if not aug:
            auto = {(r["video"], r["frame"]) for r in rows if split.get(r["video"]) == "test" and r["source"] == "auto"}
            rep.add(name, [f"{len(auto)} ảnh thuộc tập test vẫn là nhãn máy, phải chấm tay"] if auto else [])


def check_aug(name, rows, split, data, rep):
    leak = sorted({f"{r['video']} ({split[r['video']]})" for r in rows if split.get(r["video"]) in ("val", "test")})
    rep.add(name, [f"video {v} không thuộc train. Chỉ được làm giàu ảnh train" for v in leak])
    images = dict.fromkeys(r["image"] for r in rows)
    rep.add(name, [f"'{i}' phải bắt đầu bằng aug/ và chỉ gồm chữ không dấu, số, _ - . /" for i in images if not re.fullmatch(r"aug/[\w./-]+", i, re.A)])
    if (data / "aug").is_dir():
        rep.add(name, [f"không thấy ảnh {i}" for i in images if not (data / i).is_file()])


def check_data(data, rep):
    tables = {}
    for name, columns in COLUMNS.items():
        path = data / name
        if not path.is_file():
            if name not in OPTIONAL:
                rep.add(name, ["không có trong data/"])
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
            rep.add(name, [f"{v} frame {f} chưa có trong court_images.csv" for v, f in sorted(lost)])
    return tables


def check_notebooks(root, rep):
    for path in sorted((root / "notebooks").rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        name, text = path.relative_to(root).as_posix(), path.read_text(encoding="utf-8", errors="replace")
        try:
            cells = json.loads(text)["cells"]
        except (ValueError, KeyError):
            rep.add(name, ["file hỏng, thường do conflict. Lấy lại bản của người làm notebook này"])
            continue
        if path.parent.name in ("court", "foot") and not NOTEBOOK.fullmatch(path.name):
            rep.add(name, ["tên phải theo mẫu <tên>_<số>_<việc>.ipynb, ví dụ minh_01_baseline_cnn.ipynb"])
        if len(text) > 5 * MB:
            rep.add(name, [f"nặng {len(text) / MB:.0f} MB. Xóa bớt ảnh ở output, giữ dưới 5 MB"])
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        if SECRET.search(text):
            rep.add(name, ["có khóa bí mật (token, api key). Xóa khỏi notebook và hủy khóa đó trên trang đã cấp"])
        if m := BANNED.search(code):
            rep.add(name, [f"dùng model có sẵn: {m[0].strip()}"])
        if any(o.get("output_type") == "error" for c in cells for o in c.get("outputs", [])):
            rep.add(name, ["còn ô chạy bị lỗi. Chạy lại từ đầu bằng Restart and run all"], warn=True)


def check_code(root, rep):
    for path in [root / "run.py", *sorted((root / "src").rglob("*.py"))]:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            name = path.relative_to(root).as_posix()
            if m := BANNED.search(text):
                rep.add(name, [f"dùng model có sẵn: {m[0].strip()}"])
            if SECRET.search(text):
                rep.add(name, ["có khóa bí mật (token, api key)"])


def check_conflicts(root, rep):
    """CSV và notebook đã được xem ở trên, ở đây xem code và tài liệu."""
    files = [p for p in root.rglob("*") if p.suffix in (".md", ".py", ".txt") and not {".venv", "venv", "data", "runs"} & set(p.relative_to(root).parts[:1])]
    rep.add("conflict", [f"{p.relative_to(root).as_posix()} còn dấu <<<<<<< hoặc >>>>>>>" for p in sorted(files)
                         if re.search(r"^(<{7}|>{7}) ", p.read_text(encoding="utf-8", errors="replace"), re.M)])


def check_big_files(root, rep):
    """File git sẽ đưa lên. GitHub chặn file trên 100 MB."""
    try:
        out = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", "-z"],
                             cwd=root, capture_output=True, check=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return
    sizes = [(p, (root / p).stat().st_size / MB) for p in out.split("\0") if p and (root / p).is_file()]
    rep.add("file nặng", [f"{p} ({s:.0f} MB)" for p, s in sizes if s > 50])
    rep.add("ảnh, video nằm ngoài docs/", [p for p, _ in sizes
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".mp4", ".mkv", ".zip")) and not p.startswith("docs/")], warn=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # cmd trên Windows mặc định không in được tiếng Việt
    rep = Report()
    tables = check_data(ROOT / "data", rep)
    check_notebooks(ROOT, rep)
    check_code(ROOT, rep)
    check_conflicts(ROOT, rep)
    check_big_files(ROOT, rep)
    for name, rows in tables.items():
        print(f"{name}: {len(rows)} dòng")
    for title, found in (("CẢNH BÁO", rep.warnings), ("LỖI", rep.errors)):
        for line in found:
            print(f"{title}  {line}")
    print(f"\n{len(rep.errors)} lỗi, {len(rep.warnings)} cảnh báo." + ("" if rep.errors else " Mở pull request được."))
    sys.exit(bool(rep.errors))


if __name__ == "__main__":
    main()
