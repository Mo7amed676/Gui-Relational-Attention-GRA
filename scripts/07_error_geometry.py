#!/usr/bin/env python
"""Where do the clicks land? 'Cannot localize at all' vs 'picks a wrong neighbour'.

CPU only, stdlib only. Uses the shipped predictions.
    python scripts\\07_error_geometry.py --root external\\gui-primitives\\runs\\diagnostic

Per model and per source (synthetic / ui_vision) it prints:
  r_x, r_y      correlation between the click and the target centre.
                ~1.0 = the model roughly knows WHERE the target region is.
                ~0   = clicks are unrelated to the target (cannot localize / wrong scale).
  slope_x/y     slope of click vs target centre. ~1.0 = coordinates are on the right scale.
                far from 1.0 = a possible coordinate-scale problem in the harness/model output.
  fail_med_d    median distance (failed items only) from click to target centre,
                in units of the target's diagonal.
  <=3d, >10d    share of failures within 3 / beyond 10 target-diagonals
                (near = probably a neighbouring element; far = nowhere near).
  fail_med_img  same median distance as a fraction of the image diagonal.
"""
import argparse
import json
import math
from pathlib import Path


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                r["source"] = str(r.get("item_id", "")).split("-")[0]
                rows.append(r)
    return rows


def center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def diag(b):
    return math.hypot(b[2] - b[0], b[3] - b[1])


def inside(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def fit(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan"), float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx == 0 or syy == 0:
        return float("nan"), float("nan")
    return sxy / sxx, sxy / math.sqrt(sxx * syy)  # slope, r


def median(v):
    v = sorted(v)
    if not v:
        return float("nan")
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2.0


def analyse(rows):
    px, tx, py, ty, dist_t, dist_img = [], [], [], [], [], []
    for r in rows:
        p = r.get("pred_xy")
        if not p or len(p) != 2 or p[0] is None or p[1] is None:
            continue
        p = (float(p[0]), float(p[1]))
        c = center(r["target_bbox"])
        px.append(p[0]); tx.append(c[0]); py.append(p[1]); ty.append(c[1])
        if not inside(p, r["target_bbox"]):
            d = math.hypot(p[0] - c[0], p[1] - c[1])
            dist_t.append(d / max(diag(r["target_bbox"]), 1e-6))
            wh = (r.get("meta") or {}).get("image_wh")
            if wh:
                dist_img.append(d / math.hypot(wh[0], wh[1]))
    sx, rx = fit(tx, px)
    sy, ry = fit(ty, py)
    nf = len(dist_t)
    return {
        "n": len(px), "fails": nf, "slope_x": sx, "r_x": rx, "slope_y": sy, "r_y": ry,
        "fail_med_d": median(dist_t),
        "le3": sum(d <= 3 for d in dist_t) / nf if nf else float("nan"),
        "gt10": sum(d > 10 for d in dist_t) / nf if nf else float("nan"),
        "fail_med_img": median(dist_img),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/diagnostic")
    ap.add_argument("--models", default="qwen2_5_vl_7b,closed_claude_opus,closed_gpt5,os_atlas_base_7b")
    ap.add_argument("--items", default="external/gui-primitives/data/benchmark/items.jsonl",
                    help="used only for --split")
    ap.add_argument("--split", default="all", choices=["all", "human_verified", "pool"],
                    help="keep only items from this split (items.jsonl 'split' field)")
    ap.add_argument("--by-res", action="store_true",
                    help="also print r/slope per image resolution (tests a coordinate-scale problem)")
    a = ap.parse_args()

    keep = None
    if a.split != "all":
        keep = {}
        with open(a.items, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    it = json.loads(line)
                    keep[it["item_id"]] = it.get("split")
    head = (f"{'model / source':<34}{'n':>5}{'fails':>6}{'r_x':>7}{'slope_x':>9}{'r_y':>7}{'slope_y':>9}"
            f"{'fail_med_d':>12}{'<=3d':>7}{'>10d':>7}{'med_img':>9}")
    print(f"split filter: {a.split}")
    print(head)
    print("-" * len(head))
    res_lines = []
    for m in a.models.split(","):
        f = Path(a.root) / m / "diagnostic.jsonl"
        if not f.exists():
            print(f"[skip] {f}")
            continue
        rows = load(f)
        if keep is not None:
            rows = [r for r in rows if keep.get(r["item_id"]) == a.split]
        for src in sorted({r["source"] for r in rows}):
            sub = [r for r in rows if r["source"] == src]
            s = analyse(sub)
            print(f"{m + ' / ' + src:<34}{s['n']:>5}{s['fails']:>6}{s['r_x']:>7.2f}{s['slope_x']:>9.2f}"
                  f"{s['r_y']:>7.2f}{s['slope_y']:>9.2f}{s['fail_med_d']:>12.1f}"
                  f"{100 * s['le3']:>6.0f}%{100 * s['gt10']:>6.0f}%{s['fail_med_img']:>9.2f}")
            if a.by_res:
                groups = {}
                for r in sub:
                    wh = (r.get("meta") or {}).get("image_wh") or r.get("image_size")
                    groups.setdefault(tuple(wh) if wh else None, []).append(r)
                for wh, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
                    if len(g) < 15:
                        continue
                    sg = analyse(g)
                    acc = sum(inside((float(r["pred_xy"][0]), float(r["pred_xy"][1])), r["target_bbox"])
                              for r in g if r.get("pred_xy") and r["pred_xy"][0] is not None) / len(g)
                    res_lines.append(f"{m + ' / ' + src:<34}{str(wh):>14}{len(g):>5}{100 * acc:>7.1f}%"
                                     f"{sg['r_x']:>7.2f}{sg['slope_x']:>9.2f}{sg['r_y']:>7.2f}{sg['slope_y']:>9.2f}")
    if a.by_res and res_lines:
        h2 = (f"\nBY RESOLUTION (groups with n>=15)\n{'model / source':<34}{'image_wh':>14}{'n':>5}{'acc':>8}"
              f"{'r_x':>7}{'slope_x':>9}{'r_y':>7}{'slope_y':>9}")
        print(h2)
        print("-" * 93)
        print("\n".join(res_lines))


if __name__ == "__main__":
    main()
