"""Loading GUI-Primitives items (HF: kagnlp/gui-primitives)."""
import json
from collections import defaultdict
from .geometry import point_in_box

# Fields documented in the dataset card:
# item_id, pair_id, relation_idx, primitive, relation, instruction, image_path, image_size,
# anchor_id, target_id, target_bbox, distractor_bbox, source, split, human_verified,
# human_verified_clean.   Boxes are [x1, y1, x2, y2] in pixels.


def load_items(path="data/gui-primitives/data/items.jsonl", split=None):
    items = [json.loads(line) for line in open(path, encoding="utf-8")]
    if split == "human_verified_clean":
        items = [i for i in items if i["human_verified_clean"]]
    elif split == "human_verified":
        items = [i for i in items if i["human_verified"]]
    elif split == "pool":
        items = [i for i in items if i["split"] == "pool"]
    return items


def pairs(items):
    """Group items by pair_id: the two members share a screenshot and anchor, relation flipped."""
    g = defaultdict(list)
    for it in items:
        g[it["pair_id"]].append(it)
    return {k: sorted(v, key=lambda i: i["relation_idx"]) for k, v in g.items()}


def candidate_class(x, y, item):
    """'target', 'distractor' or 'neither' for a predicted click point."""
    if point_in_box(x, y, item["target_bbox"]):
        return "target"
    if point_in_box(x, y, item["distractor_bbox"]):
        return "distractor"
    return "neither"
