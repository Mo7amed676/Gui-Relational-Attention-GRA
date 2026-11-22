#!/usr/bin/env python
"""Is the 'relational failure' really about relations, or about element size / source?

CPU only, stdlib only. Uses the predictions shipped in runs/diagnostic.
    python scripts\\06_size_strata.py --root external\\gui-primitives\\runs\\diagnostic
    python scripts\\06_size_strata.py --root ... --models qwen2_5_vl_7b,closed_gpt5 --bins 16,28,48

Prints, per model:
  A) accuracy by target size (shorter side of target_bbox, in px) x source
  B) accuracy by relation x source   (does the left/right gap survive inside one source?)
Accuracy = click inside target_bbox (same rule as 05_failure_taxonomy.py at tol 0).
Note: 28 px is roughly one Qwen2.5-VL patch (general knowledge, not checked here).
"""
import argparse
import json
from collections import defaultdict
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


def correct(r):
    p = r.get("pred_xy")
    if not p or len(p) != 2 or p[0] is None or p[1] is None:
        return False
    x0, y0, x1, y1 = r["target_bbox"]
    return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


def side(r):
    x0, y0, x1, y1 = r["target_bbox"]
    return min(x1 - x0, y1 - y0)


def bin_label(v, edges):
    prev = 0
    for e in edges:
        if v < e:
            return f"{prev:g}-{e:g}px"
        prev = e
    return f">={edges[-1]:g}px"


def cell(g):
    if not g:
        return "-"
    ok = sum(correct(r) for r in g)
    return f"{ok}/{len(g)}={100 * ok / len(g):.1f}%"


def table(rows, rkey, ckey, row_order=None, col_order=None):
    cells = defaultdict(list)
    for r in rows:
        cells[(rkey(r), ckey(r))].append(r)
    rks = row_order or sorted({k[0] for k in cells}, key=str)
    cks = col_order or sorted({k[1] for k in cells}, key=str)
    print(f"{'':<24}" + "".join(f"{str(c):>22}" for c in cks) + f"{'ALL':>22}")
    for rk in rks:
        line = f"{str(rk):<24}"
        for ck in cks:
            line += f"{cell(cells.get((rk, ck), [])):>22}"
        line += f"{cell([r for (a, _), g in cells.items() if a == rk for r in g]):>22}"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/diagnostic")
    ap.add_argument("--models", default="qwen2_5_vl_7b,closed_claude_opus,closed_gpt5")
    ap.add_argument("--bins", default="16,28,48", help="edges in px for target shorter side")
    a = ap.parse_args()
    edges = [float(x) for x in a.bins.split(",")]
    order = [bin_label(e - 0.001, edges) for e in edges] + [f">={edges[-1]:g}px"]

    for m in a.models.split(","):
        f = Path(a.root) / m / "diagnostic.jsonl"
        if not f.exists():
            print(f"[skip] {f} not found")
            continue
        rows = load(f)
        print("\n" + "=" * 100 + f"\nMODEL: {m}   (n={len(rows)})")
        print("\nA) accuracy by target size x source")
        table(rows, lambda r: bin_label(side(r), edges), lambda r: r["source"], row_order=order)
        print("\nB) accuracy by relation x source")
        table(rows, lambda r: r.get("relation"), lambda r: r["source"])


if __name__ == "__main__":
    main()
