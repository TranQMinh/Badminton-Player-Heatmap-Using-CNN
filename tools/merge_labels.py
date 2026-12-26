"""Merge labels from several people into the shared file.

Prepared for: Trần Quang Minh – Meloncheo

    python tools/merge_labels.py data/labels.csv data/wip/labels_yen.csv data/wip/labels_nhu.csv
    python tools/merge_labels.py data/court_points.csv data/wip/court_points_yen.csv

The first file is the shared one, the others are each person's corrected copy. Everyone must start from the same shared version.
Rows that differ from the shared file are taken in. If two people changed the same point to different values, it stops and writes nothing.
Rows in the shared file that are missing from someone's copy are kept. Add --delete to really remove them.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

from check_data import COLUMNS, BadFile, number, read_csv


def load(path, columns):
    kind = "point" if "point" in columns else "side"
    try:
        rows = read_csv(path, columns)
    except (BadFile, FileNotFoundError) as e:
        sys.exit(f"{path}: {e}")
    table = {(r["video"], r["frame"], r[kind]): r for r in rows}
    if len(table) < len(rows):
        sys.exit(f"{path}: some points have duplicate rows. Run tools/check_data.py to see where.")
    return table


def same(a, b):
    return all(a[k] == b[k] or (number(a[k]) is not None and number(a[k]) == number(b[k])) for k in a)


def merge(base, others, delete=False):
    """others is {file name: table}. Returns (new table, statistics, points two people changed differently)."""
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
    """Visible points in one row: 1 court point, or up to 2 feet."""
    return [(number(r["u" + i]), number(r["v" + i])) for i in (("",) if "point" in r else "12") if r["u" + i]]


def gap(c):
    """How many pixels two people differ by, to compare two independent label sets. For feet, take the foot that is further off."""
    a, b = (points(r) if r else [] for r in (c[0][1], c[-1][1]))
    if not a or len(a) != len(b):
        return ""
    # when the feet are almost vertically aligned, two people may order left and right differently: try both pairings
    far = min(max(math.dist(p, q) for p, q in zip(a, x)) for x in (b, b[::-1]))
    return f"  gap {far:.1f} px"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Merge labels from several people into the shared file")
    ap.add_argument("shared")
    ap.add_argument("personal", nargs="+")
    ap.add_argument("--delete", action="store_true", help="remove rows from the shared file that a personal copy no longer has")
    args = ap.parse_args()
    columns = COLUMNS.get(Path(args.shared).name)
    if not columns or Path(args.shared).name not in ("labels.csv", "court_points.csv"):
        sys.exit("The first file must be data/labels.csv or data/court_points.csv")
    base = load(args.shared, columns)
    new, stats, clash = merge(base, {p: load(p, columns) for p in args.personal}, args.delete)
    for name, (changed, added, gone) in stats.items():
        print(f"{name}: {changed} rows changed, {added} added, {gone} missing compared with the shared file ({'deleted' if args.delete else 'kept'})")
    if clash:
        print(f"\n{len(clash)} points were changed differently, nothing written. Both people should check and agree on:")
        for k, c in clash[:40]:
            print(f"  {k[0]} frame {k[1]} {k[2]}: " + " | ".join(f"{Path(n).name} = " + (" and ".join(f"({u:g}, {v:g})" for u, v in points(r)) or "hidden" if r else "deleted") for n, r in c) + gap(c))
        sys.exit(1)
    with open(args.shared, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(new.values())
    print(f"Wrote {len(new)} rows to {args.shared}. Review with: git diff --stat")


if __name__ == "__main__":
    main()
