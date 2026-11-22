#!/usr/bin/env python
"""Failure taxonomy from the GUI-Primitives predictions shipped in runs/diagnostic.

CPU only, standard library only.

Run from inside external/gui-primitives (or pass --root):
    python 05_failure_taxonomy.py
    python 05_failure_taxonomy.py --detail qwen2_5_vl_7b

Assumptions (check them against your data):
  * bbox = [x0, y0, x1, y1] and pred_xy = [x, y], both in original-image pixels.
  * "correct at tol=0" means the click is inside target_bbox. If that rate does not
    match the accuracy printed by 06_analyze.py (e.g. 0.220 for qwen2_5_vl_7b),
    the paper's scoring rule differs from this one: read guiprim's scoring code.
  * Twin pairs = rows sharing pair_id AND image_path (exactly 2 rows).
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                r["source"] = str(r.get("item_id", "")).split("-")[0]  # synthetic / ui_vision
                rows.append(r)
    return rows


def crosstab(rows, tol):
    """accuracy (click inside target) per primitive x source."""
    cells = defaultdict(list)
    sources = sorted({r["source"] for r in rows})
    for r in rows:
        cells[(r.get("primitive"), r["source"])].append(r)
    print(f"\n{'primitive x source':<22}" + "".join(f"{s:>22}" for s in sources))
    for p in sorted({r.get("primitive") for r in rows}, key=str):
        line = f"{str(p):<22}"
        for s in sources:
            g = cells.get((p, s), [])
            ok = sum(classify(r, tol) == "target" for r in g)
            line += f"{(f'{ok}/{len(g)} = ' + pct(ok, len(g)) + '%') if g else '-':>22}"
        print(line)


def dist_to_box(x, y, b):
    x0, y0, x1, y1 = b
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return math.hypot(dx, dy)


def get_pred(row):
    p = row.get("pred_xy")
    if not p or len(p) != 2 or p[0] is None or p[1] is None:
        return None
    return float(p[0]), float(p[1])


def classify(row, tol):
    """target / distractor / off / no_pred. Target has priority when boxes overlap."""
    p = get_pred(row)
    if p is None:
        return "no_pred"
    dt = dist_to_box(p[0], p[1], row["target_bbox"])
    dd = dist_to_box(p[0], p[1], row["distractor_bbox"])
    if dt <= tol:
        return "target"
    if dd <= tol:
        return "distractor"
    return "off"


def out_of_image(row):
    p = get_pred(row)
    wh = (row.get("meta") or {}).get("image_wh")
    if p is None or not wh:
        return False
    return not (0 <= p[0] <= wh[0] and 0 <= p[1] <= wh[1])


def twin_stats(rows, same_px):
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("pair_id"), r.get("image_path"))].append(r)
    pairs = [g for g in groups.values() if len(g) == 2]
    st = Counter()
    for a, b in pairs:
        pa, pb = get_pred(a), get_pred(b)
        if pa is None or pb is None:
            continue
        st["pairs"] += 1
        ca = classify(a, 0) == "target"
        cb = classify(b, 0) == "target"
        st["both_correct"] += ca and cb
        st["one_correct"] += ca != cb
        st["none_correct"] += (not ca) and (not cb)
        st["same_click"] += math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= same_px
    return st


def pct(a, b):
    return f"{100.0 * a / b:5.1f}" if b else "  n/a"


def summarize(rows, tols, same_px):
    n = len(rows)
    out = {"n": n}
    for t in tols:
        c = Counter(classify(r, t) for r in rows)
        out[f"target@{t}"] = c["target"] / n
        out[f"distractor@{t}"] = c["distractor"] / n
        out[f"off@{t}"] = c["off"] / n
    out["no_pred"] = sum(classify(r, 0) == "no_pred" for r in rows)
    out["out_of_image"] = sum(out_of_image(r) for r in rows)
    ts = twin_stats(rows, same_px)
    out["pairs"] = ts["pairs"]
    out["both_correct"] = ts["both_correct"] / ts["pairs"] if ts["pairs"] else float("nan")
    out["same_click"] = ts["same_click"] / ts["pairs"] if ts["pairs"] else float("nan")
    return out


def detail(rows, key, tol):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(key)].append(r)
    print(f"\n{key:<22} {'n':>4} {'target%':>8} {'distr%':>7} {'off%':>6}")
    for k in sorted(groups, key=lambda k: str(k)):
        g = groups[k]
        c = Counter(classify(r, tol) for r in g)
        print(f"{str(k):<22} {len(g):>4} {pct(c['target'], len(g)):>8} "
              f"{pct(c['distractor'], len(g)):>7} {pct(c['off'], len(g)):>6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/diagnostic")
    ap.add_argument("--file", default="diagnostic.jsonl")
    ap.add_argument("--tols", default="0,10,28", help="pixel tolerances, comma separated")
    ap.add_argument("--same-px", type=float, default=10.0,
                    help="two twin clicks closer than this count as the SAME click")
    ap.add_argument("--detail", default=None, help="model dir name: per-primitive/relation table")
    ap.add_argument("--csv", default="failure_taxonomy.csv")
    a = ap.parse_args()

    tols = [float(t) for t in a.tols.split(",")]
    root = Path(a.root)
    results = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        f = d / a.file
        if f.exists():
            rows = load(f)
            if rows:
                results[d.name] = (rows, summarize(rows, tols, a.same_px))
    if not results:
        raise SystemExit(f"no {a.file} found under {root}")

    t0 = f"{tols[0]:g}"
    order = sorted(results, key=lambda m: -results[m][1][f"target@{tols[0]}"])
    head = (f"{'model':<24}{'n':>5} {'acc%':>6} {'distr%':>7} {'off%':>6} | "
            + " ".join(f"off%@{t:g}px" for t in tols[1:])
            + " | twins: both% same-click%")
    print(head)
    print("-" * len(head))
    for m in order:
        s = results[m][1]
        offs = " ".join(f"{100 * s[f'off@{t}']:>8.1f}" for t in tols[1:])
        print(f"{m:<24}{s['n']:>5} {100 * s['target@' + str(tols[0])]:>6.1f} "
              f"{100 * s['distractor@' + str(tols[0])]:>7.1f} {100 * s['off@' + str(tols[0])]:>6.1f} | "
              f"{offs} | {100 * s['both_correct']:>9.1f} {100 * s['same_click']:>11.1f}")
        if s["no_pred"] or s["out_of_image"]:
            print(f"   ! {m}: no_pred={s['no_pred']} out_of_image={s['out_of_image']}")

    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        keys = list(next(iter(results.values()))[1].keys())
        w = csv.writer(f)
        w.writerow(["model"] + keys)
        for m in order:
            w.writerow([m] + [results[m][1][k] for k in keys])
    print(f"\nwrote {a.csv}  (tolerances in px, tol0 = {t0})")

    if a.detail:
        if a.detail not in results:
            raise SystemExit(f"unknown model {a.detail}; have: {', '.join(results)}")
        rows = results[a.detail][0]
        detail(rows, "primitive", tols[0])
        detail(rows, "relation", tols[0])
        detail(rows, "source", tols[0])
        crosstab(rows, tols[0])
        groups = defaultdict(list)
        for r in rows:
            groups[(r.get("pair_id"), r.get("image_path"))].append(r)
        print(f"\ntwin groups by size: {dict(Counter(len(g) for g in groups.values()))}")


if __name__ == "__main__":
    main()
