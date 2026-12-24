"""Gộp nhãn của nhiều người vào file chung.

Biên soạn cho: Trần Quang Minh – Meloncheo

    python tools/gop_nhan.py data/labels.csv data/dang_lam/labels_yen.csv data/dang_lam/labels_nhu.csv
    python tools/gop_nhan.py data/court_points.csv data/dang_lam/court_points_yen.csv

File đầu là bản chung, các file sau là bản từng người đã sửa. Mọi người phải bắt đầu từ cùng một bản chung.
Dòng nào khác bản chung thì được lấy vào. Hai người sửa cùng một điểm ra hai số khác nhau thì dừng, không ghi gì.
Dòng có trong bản chung nhưng thiếu ở bản của một người được giữ lại. Muốn xóa thật thì thêm --xoa.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

from kiem_tra import COLUMNS, BadFile, number, read_csv


def load(path, columns):
    kind = "point" if "point" in columns else "side"
    try:
        rows = read_csv(path, columns)
    except (BadFile, FileNotFoundError) as e:
        sys.exit(f"{path}: {e}")
    table = {(r["video"], r["frame"], r[kind]): r for r in rows}
    if len(table) < len(rows):
        sys.exit(f"{path}: có điểm bị lặp dòng. Chạy tools/kiem_tra.py để xem chỗ nào.")
    return table


def same(a, b):
    return all(a[k] == b[k] or (number(a[k]) is not None and number(a[k]) == number(b[k])) for k in a)


def merge(base, others, delete=False):
    """others là {tên file: bảng}. Trả về (bảng mới, thống kê, danh sách điểm hai người sửa khác nhau)."""
    changes, stats = {}, {}
    for name, table in others.items():
        mine = {k: r for k, r in table.items() if k not in base or not same(r, base[k])}
        gone = [k for k in base if k not in table]
        if delete:
            mine.update(dict.fromkeys(gone))
        stats[name] = (sum(k in base and r is not None for k, r in mine.items()), sum(k not in base for k in mine), len(gone))
        for k, r in mine.items():
            changes.setdefault(k, []).append((name, r))
    clash = [(k, c) for k, c in changes.items()
             if any((r is None) != (c[0][1] is None) or (r is not None and not same(r, c[0][1])) for _, r in c)]
    new = {**base, **{k: c[0][1] for k, c in changes.items()}}
    return {k: r for k, r in new.items() if r is not None}, stats, clash


def points(r):
    """Các điểm thấy được trong một dòng: 1 điểm sân, hoặc tối đa 2 bàn chân."""
    return [(number(r["u" + i]), number(r["v" + i])) for i in (("",) if "point" in r else "12") if r["u" + i]]


def gap(c):
    """Hai người lệch nhau bao nhiêu pixel, để so hai bản chấm độc lập. Với chân thì lấy bàn chân lệch nhiều hơn."""
    a, b = (points(r) if r else [] for r in (c[0][1], c[-1][1]))
    if not a or len(a) != len(b):
        return ""
    # hai chân gần thẳng hàng dọc thì hai người có thể xếp trái, phải khác nhau: thử cả hai cách ghép
    far = min(max(math.dist(p, q) for p, q in zip(a, x)) for x in (b, b[::-1]))
    return f"  lệch {far:.1f} px"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Gộp nhãn của nhiều người vào file chung")
    ap.add_argument("chung")
    ap.add_argument("ban_rieng", nargs="+")
    ap.add_argument("--xoa", action="store_true", help="xóa khỏi bản chung các dòng mà bản riêng không còn")
    args = ap.parse_args()
    columns = COLUMNS.get(Path(args.chung).name)
    if not columns or Path(args.chung).name not in ("labels.csv", "court_points.csv"):
        sys.exit("File đầu phải là data/labels.csv hoặc data/court_points.csv")
    base = load(args.chung, columns)
    new, stats, clash = merge(base, {p: load(p, columns) for p in args.ban_rieng}, args.xoa)
    for name, (changed, added, gone) in stats.items():
        print(f"{name}: sửa {changed} dòng, thêm {added} dòng, thiếu {gone} dòng so với bản chung ({'xóa' if args.xoa else 'giữ lại'})")
    if clash:
        print(f"\n{len(clash)} điểm bị sửa khác nhau, chưa ghi gì. Hai người xem lại rồi sửa cho giống nhau:")
        for k, c in clash[:40]:
            print(f"  {k[0]} frame {k[1]} {k[2]}: " + " | ".join(f"{Path(n).name} = " + (" và ".join(f"({u:g}; {v:g})" for u, v in points(r)) or "bị che" if r else "xóa") for n, r in c) + gap(c))
        sys.exit(1)
    with open(args.chung, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(new.values())
    print(f"Đã ghi {len(new)} dòng vào {args.chung}. Xem lại bằng: git diff --stat")


if __name__ == "__main__":
    main()
