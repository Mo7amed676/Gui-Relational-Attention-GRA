"""Look at GUI-Primitives items: green box = target, red box = distractor.

Usage:  python scripts/inspect_item.py 5      # saves the first 5 items to runs/inspect/
Assumes `python scripts/00_download_data.py` put the dataset in data/gui-primitives.
If the paths below do not match what was downloaded, run `ls data/gui-primitives` and adjust.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

root = Path("data/gui-primitives")
items = [json.loads(line) for line in open(root / "data" / "items.jsonl", encoding="utf-8")]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
out = Path("runs/inspect")
out.mkdir(parents=True, exist_ok=True)
for it in items[:n]:
    img = Image.open(root / it["image_path"]).convert("RGB")
    d = ImageDraw.Draw(img)
    d.rectangle(it["target_bbox"], outline=(0, 200, 0), width=4)
    d.rectangle(it["distractor_bbox"], outline=(220, 0, 0), width=4)
    p = out / f'{it["item_id"]}.png'
    img.save(p)
    print(it["item_id"], "|", it["instruction"], "| size", it["image_size"], "->", p)
