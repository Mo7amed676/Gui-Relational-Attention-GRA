# Link benchmark items to corpus elements (find target + anchor bboxes).
# Args: --items items.jsonl --corpus ui_corpus.jsonl [--manifest ui_vision_manifest.jsonl]
# Stdlib only. Prints item keys, then how many items could be linked.
import argparse, json, os, collections


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args()

    items = load(a.items)
    print("n items:", len(items))
    print("item keys:", sorted(items[0].keys()))
    print("first item:", {k: str(v)[:120] for k, v in items[0].items()})

    recs = load(a.corpus)
    if a.manifest and os.path.exists(a.manifest):
        recs += [r for r in load(a.manifest) if "elements" in r]
    by_img = {}
    for r in recs:
        by_img[os.path.basename(r["image_path"])] = r
    print("corpus images:", len(by_img))

    found_img = matched = anchor_found = 0
    per_rel = collections.defaultdict(lambda: [0, 0, 0])  # n, matched, anchor
    for it in items:
        rel = str(it.get("relation", "?"))
        per_rel[rel][0] += 1
        r = by_img.get(os.path.basename(str(it.get("image_path", ""))))
        if not r:
            continue
        found_img += 1
        tb = it.get("bbox") or it.get("target_bbox")
        if not tb:
            continue
        best = max(r["elements"], key=lambda e: iou(tb, e["bbox"]))
        if iou(tb, best["bbox"]) < 0.8:
            continue
        matched += 1
        per_rel[rel][1] += 1
        instr = str(it.get("instruction", "")).lower()
        cands = [e for e in r["elements"] if e["id"] != best["id"]
                 and e.get("text") and len(e["text"]) > 2 and e["text"].lower() in instr]
        if cands:
            anchor_found += 1
            per_rel[rel][2] += 1
    print(f"image in corpus: {found_img}/{len(items)}")
    print(f"target bbox matched (IoU>=0.8): {matched}")
    print(f"anchor text found in instruction: {anchor_found}")
    print("\nrelation  n  target_matched  anchor_found")
    for k, (n, m, an) in sorted(per_rel.items()):
        print(f"{k:28s} {n:4d} {m:4d} {an:4d}")


if __name__ == "__main__":
    main()
