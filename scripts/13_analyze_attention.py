"""Steps 8-9: analyse the attention files written by 12_extract_attention.py (CPU only).

Inputs : --attn  folder with one <pair_id>.npz per twin pair
         --items items.jsonl      (primitive / source per item)
         --preds results/<model>_t4_fp16.jsonl  (to know which items the model got right)
Outputs (in --out): heads_ranked.csv, enrichment_by_layer.csv, and a printed summary.

A. Sanity (step 8): "target enrichment" = (share of visual attention inside the target box) / (share of
   visual cells that are target). 1.0 = attention ignores the box; >1 = attends to it. Compared between
   items the model got right and wrong.
B. Twin divergence (step 9): per (query set, layer, head) Jensen-Shannon divergence between the twin maps.
   contrast = mean divergence on WORKS primitives - mean on FAILS primitives, with a bootstrap CI over pairs and a
   label-permutation threshold on the max |contrast| over all heads (controls the many-heads problem).
   Also run on per-pair-normalised divergence (divergence / that pair's mean divergence) to remove image effects.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--attn", required=True)
ap.add_argument("--items", required=True)
ap.add_argument("--preds", required=True)
ap.add_argument("--out", default="results/attn_analysis")
ap.add_argument("--works", default="list_ordinal")
ap.add_argument("--fails", default="containment,occlusion,alignment")
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--perm", type=int, default=500)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)
QN = ["last", "instr"]

items = {}
for l in open(a.items, encoding="utf-8"):
    if l.strip():
        r = json.loads(l); items[r["item_id"]] = r
ok = {}
for l in open(a.preds, encoding="utf-8"):
    if l.strip():
        r = json.loads(l); xy, b = r["pred_xy"], r["target_bbox"]
        ok[r["item_id"]] = int(xy is not None and b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3])

P, E = [], []   # pair-level, item-level records
for f in sorted(glob.glob(os.path.join(a.attn, "*.npz"))):
    d = np.load(f)
    ids = [str(x) for x in d["item_ids"]]
    prim = items[ids[0]]["primitive"]
    P.append(dict(pair=os.path.basename(f)[:-4], prim=prim, jsd=d["jsd"], cdist=d["cdist"]))
    for j in range(2):
        share_t = d[f"mass_t_{j}"] / np.maximum(d[f"vis_mass_{j}"], 1e-12)
        area_t = float(d[f"n_cells_t_{j}"]) / float(d[f"n_vis_{j}"])
        E.append(dict(item=ids[j], prim=prim, ok=ok.get(ids[j], -1), enr=share_t / area_t))
print(f"pairs: {len(P)} | items: {len(E)}")
print(pd.Series([p["prim"] for p in P]).value_counts().to_string())

# ---------- A. sanity: target enrichment ----------
enr = np.stack([e["enr"] for e in E])               # (N,Q,L,H)
oks = np.array([e["ok"] for e in E])
print("\n== A. target enrichment (1.0 = no preference), mean over heads ==")
for qi, qn in enumerate(QN):
    m = enr[:, qi].mean(axis=(1, 2))
    row = f"[{qn}] all items {m.mean():.2f}"
    for lab, v in (("right", 1), ("wrong", 0)):
        sel = oks == v
        if sel.sum():
            row += f" | model {lab}: {m[sel].mean():.2f} (n={sel.sum()})"
    print(row)
rows = []
for qi, qn in enumerate(QN):
    for li in range(enr.shape[2]):
        r = dict(query=qn, layer=li, all=enr[:, qi, li].mean())
        for lab, v in (("right", 1), ("wrong", 0)):
            sel = oks == v
            r[lab] = enr[sel][:, qi, li].mean() if sel.sum() else np.nan
        rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(a.out, "enrichment_by_layer.csv"), index=False)

# ---------- B. twin divergence contrast ----------
works = set(a.works.split(",")); fails = set(a.fails.split(","))
prims = np.array([p["prim"] for p in P])
J = np.stack([p["jsd"] for p in P])                  # (N,Q,L,H)
Jn = J / J.mean(axis=(1, 2, 3), keepdims=True)
iw, ifl = np.where(np.isin(prims, list(works)))[0], np.where(np.isin(prims, list(fails)))[0]
print(f"\n== B. twin divergence: works={sorted(works)} (n={len(iw)}) vs fails={sorted(fails)} (n={len(ifl)}) ==")
if len(iw) < 3 or len(ifl) < 3:
    raise SystemExit("not enough pairs in a group yet")

def contrast(X, w, f):
    return X[w].mean(0) - X[f].mean(0)

out_rows = []
for name, X in (("raw", J), ("normalised", Jn)):
    c = contrast(X, iw, ifl)                         # (Q,L,H)
    bs = np.empty((a.boot,) + c.shape, dtype=np.float32)
    for b in range(a.boot):
        bs[b] = contrast(X, rng.choice(iw, len(iw)), rng.choice(ifl, len(ifl)))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    allidx = np.concatenate([iw, ifl]); nw = len(iw)
    mx = np.empty(a.perm)
    for k in range(a.perm):
        sh = rng.permutation(allidx)
        mx[k] = np.abs(contrast(X, sh[:nw], sh[nw:])).max()
    thr = np.percentile(mx, 95)
    print(f"[{name}] max|contrast| under shuffled labels, 95th pct = {thr:.5f}")
    for qi, qn in enumerate(QN):
        for li in range(c.shape[1]):
            for hi_ in range(c.shape[2]):
                out_rows.append(dict(kind=name, query=qn, layer=li, head=hi_, contrast=c[qi, li, hi_],
                                     ci_lo=lo[qi, li, hi_], ci_hi=hi[qi, li, hi_],
                                     passes_perm=bool(abs(c[qi, li, hi_]) > thr),
                                     jsd_works=X[iw][:, qi, li, hi_].mean(), jsd_fails=X[ifl][:, qi, li, hi_].mean()))
df = pd.DataFrame(out_rows)
df.to_csv(os.path.join(a.out, "heads_ranked.csv"), index=False)
pd.set_option("display.width", 200)
for name in ("raw", "normalised"):
    s = df[df.kind == name]
    print(f"\n[{name}] heads passing the permutation threshold: {int(s.passes_perm.sum())} of {len(s)}")
    print(s.reindex(s.contrast.abs().sort_values(ascending=False).index).head(10)
          [["query", "layer", "head", "contrast", "ci_lo", "ci_hi", "passes_perm"]].round(5).to_string(index=False))
print("\nsaved to", a.out)
