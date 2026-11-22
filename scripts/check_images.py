#!/usr/bin/env python
"""Check that every benchmark item has its image on disk, and that the image size
matches the item's recorded size (so the bboxes are in the same pixel space).

Run from your project root:
    python scripts\\check_images.py
    python scripts\\check_images.py --items external\\gui-primitives\\data\\benchmark\\items.jsonl --root data\\gui-primitives
Matching is by file name (the paths in items.jsonl point to the authors' machine).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=r"external\gui-primitives\data\benchmark\items.jsonl")
    ap.add_argument("--root", default=r"data\gui-primitives")
    a = ap.parse_args()

    by_name = defaultdict(list)
    for p in Path(a.root).rglob("*.png"):
        by_name[p.name].append(p)
    dup = {k: v for k, v in by_name.items() if len(v) > 1}

    items = [json.loads(x) for x in open(a.items, encoding="utf-8") if x.strip()]
    missing, size_bad, ok = [], [], 0
    used = set()
    for it in items:
        name = Path(str(it["image_path"]).replace("\\", "/")).name
        hits = by_name.get(name)
        if not hits:
            missing.append(it)
            continue
        used.add(name)
        want = it.get("image_size")
        if want:
            with Image.open(hits[0]) as im:
                if list(im.size) != list(want):
                    size_bad.append((it["item_id"], list(im.size), want))
                    continue
        ok += 1

    print(f"items: {len(items)}  | pngs on disk: {sum(len(v) for v in by_name.values())}"
          f"  | unique png names: {len(by_name)}")
    print(f"OK (found + size matches): {ok}")
    print(f"missing image: {len(missing)}  by source: "
          f"{dict(Counter(m.get('source', m['item_id'].split('-')[0]) for m in missing))}")
    print(f"size mismatch: {len(size_bad)}")
    for s in size_bad[:5]:
        print("   ", s)
    print(f"png names with several copies (ambiguous): {len(dup)}")
    print(f"pngs not used by any item: {len(by_name) - len(used)}")
    for m in missing[:5]:
        print("   missing e.g.", m["item_id"], m["image_path"])


if __name__ == "__main__":
    main()
