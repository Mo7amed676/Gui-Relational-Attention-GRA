#!/usr/bin/env python
"""Anchor-collapse on the ui_vision items (the only ones with anchor bboxes in the corpus).

CPU only, stdlib only. Run from project root:
  python scripts/09_anchor_collapse.py --root external/gui-primitives/runs/diagnostic \
      --corpus data/gui-primitives/data/ui_corpus.jsonl
For each model, among FAILED ui_vision items: where did the click land?
  on_anchor   = inside the anchor (reference) element  -> anchor-collapse
  on_distr    = inside the distractor box
  near_anchor = within 1 anchor-diagonal of the anchor box (not inside)
  other       = anywhere else
Also: median distance of the failed click to the anchor vs to the target (in px).
"""
import argparse, json, math, statistics as st
from pathlib import Path


def dist(x, y, b):
    return math.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3]))


def diag(b):
    return math.hypot(b[2] - b[0], b[3] - b[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--file", default="diagnostic.jsonl")
    a = ap.parse_args()

    el = {}
    with open(a.corpus, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                for e in r["elements"]:
                    el[e["id"]] = e["bbox"]
    print(f"corpus elements: {len(el)}")
    anchor_of = {}
    with open(a.items, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                it = json.loads(l)
                anchor_of[it["item_id"]] = it.get("anchor_id")
    print(f"items with anchor_id: {sum(v is not None for v in anchor_of.values())}")

    hdr = f"{'model':<22}{'n_ui':>5}{'fail':>5} | {'on_anchor%':>10}{'on_distr%':>10}{'near_anc%':>10}{'other%':>8} | {'med d_anchor':>12}{'med d_target':>13}"
    print(hdr)
    print("-" * len(hdr))
    for d in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        f = d / a.file
        if not f.exists():
            continue
        n = fail = 0
        cnt = {"on_anchor": 0, "on_distr": 0, "near_anchor": 0, "other": 0}
        da, dt = [], []
        for l in open(f, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if not str(r.get("item_id", "")).startswith("ui_vision"):
                continue
            ab = el.get(anchor_of.get(r.get("item_id")))
            p = r.get("pred_xy")
            if ab is None or not p or p[0] is None:
                continue
            n += 1
            x, y = float(p[0]), float(p[1])
            tb, db = r["target_bbox"], r["distractor_bbox"]
            if dist(x, y, tb) == 0:
                continue
            fail += 1
            if dist(x, y, ab) == 0:
                cnt["on_anchor"] += 1
            elif dist(x, y, db) == 0:
                cnt["on_distr"] += 1
            elif dist(x, y, ab) <= diag(ab):
                cnt["near_anchor"] += 1
            else:
                cnt["other"] += 1
            da.append(dist(x, y, ab))
            dt.append(dist(x, y, tb))
        if fail:
            pc = lambda k: 100 * cnt[k] / fail
            print(f"{d.name:<22}{n:>5}{fail:>5} | {pc('on_anchor'):>10.1f}{pc('on_distr'):>10.1f}"
                  f"{pc('near_anchor'):>10.1f}{pc('other'):>8.1f} | {st.median(da):>12.0f}{st.median(dt):>13.0f}")


if __name__ == "__main__":
    main()
