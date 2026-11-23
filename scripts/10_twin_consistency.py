# Twin consistency from shipped predictions (CPU only).
#
# For every model and every primitive (and relation) it reports, over twin pairs:
#   acc        item-level accuracy (prediction inside the target box)
#   both       share of pairs where BOTH twins are correct
#   both_exp   acc^2, what "both" would be if the two twins were independent
#   same_click share of pairs where the two predictions are nearly identical
#              (distance between the two clicks <= same_frac * distance between the two target centers)
# 95% CIs come from a bootstrap that resamples whole IMAGES (items on one image are not independent).
#
# Run:
#   python scripts\10_twin_consistency.py --root external\gui-primitives\runs\diagnostic
# Optional: --items data\gui-primitives\data\items.jsonl  (adds a "source" column: real vs synthetic arm)

import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def inside(xy, b):
    return b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3]


def valid_xy(xy):
    return (isinstance(xy, (list, tuple)) and len(xy) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy))


def build_pairs(rows, same_frac, source_of):
    # group items by pair_id; keep only pairs that have exactly 2 items with valid predictions
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    pairs = []
    skipped = 0
    for pid, items in by_pair.items():
        if len(items) != 2 or not all(valid_xy(i.get("pred_xy")) for i in items):
            skipped += 1
            continue
        a, b = items
        ca, cb = center(a["target_bbox"]), center(b["target_bbox"])
        dt = math.dist(ca, cb)
        dp = math.dist(a["pred_xy"], b["pred_xy"])
        ok_a = inside(a["pred_xy"], a["target_bbox"])
        ok_b = inside(b["pred_xy"], b["target_bbox"])
        pairs.append({
            "image": a["image_path"],
            "primitive": a["primitive"],
            "relations": "|".join(sorted([a["relation"], b["relation"]])),
            "source": source_of.get(a["item_id"], ""),
            "ok_a": ok_a, "ok_b": ok_b,
            "same": bool(dt > 0 and dp <= same_frac * dt),
        })
    return pairs, skipped


def stats(pairs):
    n = len(pairs)
    acc = sum(p["ok_a"] + p["ok_b"] for p in pairs) / (2 * n)
    both = sum(p["ok_a"] and p["ok_b"] for p in pairs) / n
    same = sum(p["same"] for p in pairs) / n
    return acc, both, acc * acc, same


def bootstrap(pairs, n_boot, rng):
    # resample whole images with replacement
    by_img = defaultdict(list)
    for p in pairs:
        by_img[p["image"]].append(p)
    imgs = list(by_img)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(imgs), len(imgs))
        sample = [p for k in pick for p in by_img[imgs[k]]]
        out.append(stats(sample))
    arr = np.array(out)
    lo = np.percentile(arr, 2.5, axis=0)
    hi = np.percentile(arr, 97.5, axis=0)
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding <model>/diagnostic.jsonl (searched recursively)")
    ap.add_argument("--items", default=None, help="optional items.jsonl to add the source arm")
    ap.add_argument("--same-frac", type=float, default=0.25)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-pairs", type=int, default=10)
    ap.add_argument("--out", default="results/twin_consistency.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    source_of = {}
    if args.items:
        for it in read_jsonl(args.items):
            source_of[it["item_id"]] = it.get("source", "")

    files = sorted(Path(args.root).rglob("diagnostic.jsonl"))
    if not files:
        sys.exit(f"no diagnostic.jsonl found under {args.root}")

    rng = np.random.default_rng(args.seed)
    rows_out = []
    for f in files:
        model = f.parent.name
        pairs, skipped = build_pairs(list(read_jsonl(f)), args.same_frac, source_of)
        if not pairs:
            print(f"[skip] {model}: no usable pairs"); continue
        print(f"\n== {model}: {len(pairs)} pairs ({skipped} skipped: missing twin or no prediction)")

        groups = [("ALL", "ALL", pairs)]
        for prim in sorted({p["primitive"] for p in pairs}):
            groups.append(("primitive", prim, [p for p in pairs if p["primitive"] == prim]))
        for rel in sorted({p["relations"] for p in pairs}):
            groups.append(("relations", rel, [p for p in pairs if p["relations"] == rel]))
        if args.items:
            srcs = sorted({p["source"] for p in pairs if p["source"]})
            for src in srcs:
                groups.append(("source", src, [p for p in pairs if p["source"] == src]))
            # primitive x source: containment and occlusion exist only in the synthetic arm,
            # so a fair comparison between primitives has to stay inside ONE arm
            for src in srcs:
                for prim in sorted({p["primitive"] for p in pairs}):
                    g = [p for p in pairs if p["source"] == src and p["primitive"] == prim]
                    groups.append(("primitive@" + src, prim, g))

        for kind, name, g in groups:
            if len(g) < args.min_pairs:
                continue
            acc, both, both_exp, same = stats(g)
            lo, hi = bootstrap(g, args.boot, rng)
            # same-click among pairs where BOTH twins missed: separates "ignored the relation"
            # from "both clicks landed on the same wrong spot"
            bw = [p for p in g if not p["ok_a"] and not p["ok_b"]]
            same_bw = (sum(p["same"] for p in bw) / len(bw)) if bw else float("nan")
            rows_out.append({
                "model": model, "kind": kind, "group": name, "n_pairs": len(g),
                "acc": acc, "both": both, "both_exp": both_exp, "same_click": same,
                "both_lo": lo[1], "both_hi": hi[1], "same_lo": lo[3], "same_hi": hi[3],
                "n_both_wrong": len(bw), "same_given_both_wrong": same_bw,
            })
            if kind in ("ALL", "primitive") or kind.startswith("primitive@"):
                if kind.startswith("primitive@"):
                    name = f"{name}@{kind.split('@')[1]}"
                print(f"  {name:14s} n={len(g):4d}  acc={acc:.2f}  both={both:.2f} (indep {both_exp:.2f})  "
                      f"same_click={same:.2f} [{lo[3]:.2f},{hi[3]:.2f}]")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)
    print(f"\nwrote {args.out} ({len(rows_out)} rows)")


if __name__ == "__main__":
    main()