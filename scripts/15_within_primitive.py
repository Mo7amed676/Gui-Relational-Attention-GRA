"""Confound check (CPU): do the heads from step 9 still separate model-success from model-failure
WITHIN the same primitive?  (Removes the "task type / image type" confound of the works-vs-fails comparison.)

Pair label: success = at least one of the two clicks is correct (default) or both (--success both).
Strata = primitive (optionally restricted to --prims and --sources). Only strata with >= --min pairs in
BOTH groups are used. Contrast per head = mean over strata of (JSD of success pairs - JSD of failure pairs).
Bootstrap CI resamples pairs within strata; permutation threshold shuffles labels within strata (max over heads).
Also prints how the top heads of the earlier works-vs-fails analysis (--ranked heads_ranked.csv) behave here.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--attn", required=True)
ap.add_argument("--items", required=True)
ap.add_argument("--preds", required=True)
ap.add_argument("--ranked", default=None, help="heads_ranked.csv from script 13 for the same model")
ap.add_argument("--out", default="results/within_primitive")
ap.add_argument("--prims", default="", help="comma list; empty = all primitives")
ap.add_argument("--sources", default="", help="comma list of item 'source' values to keep; empty = all")
ap.add_argument("--success", choices=["any", "both"], default="any")
ap.add_argument("--min", type=int, default=8)
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--perm", type=int, default=500)
ap.add_argument("--top", type=int, default=15)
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

keep_p = set(x for x in a.prims.split(",") if x)
keep_s = set(x for x in a.sources.split(",") if x)
prim, lab, J = [], [], []
for f in sorted(glob.glob(os.path.join(a.attn, "*.npz"))):
    d = np.load(f)
    ids = [str(x) for x in d["item_ids"]]
    it = items[ids[0]]
    if keep_p and it["primitive"] not in keep_p: continue
    if keep_s and it.get("source") not in keep_s: continue
    if any(i not in ok for i in ids): continue
    r = [ok[i] for i in ids]
    prim.append(it["primitive"])
    lab.append(int(all(r) if a.success == "both" else any(r)))
    J.append(d["jsd"])
prim = np.array(prim); lab = np.array(lab); J = np.stack(J)             # (N,Q,L,H)
Jn = J / J.mean(axis=(1, 2, 3), keepdims=True)

strata = {}
print(f"pairs used: {len(lab)} | success rule: {a.success} | sources: {sorted(keep_s) or 'all'}")
for p in sorted(set(prim)):
    s = np.where(prim == p)[0]
    n1, n0 = int(lab[s].sum()), int(len(s) - lab[s].sum())
    use = n1 >= a.min and n0 >= a.min
    print(f"  {p:20s} success={n1:3d} fail={n0:3d} {'USED' if use else 'skipped (too few in one group)'}")
    if use:
        strata[p] = (s[lab[s] == 1], s[lab[s] == 0])
if not strata:
    raise SystemExit("no primitive has enough pairs in both groups")

def contrast(X, st):
    return np.mean([X[w].mean(0) - X[f].mean(0) for w, f in st.values()], axis=0)

rows = []
for name, X in (("raw", J), ("normalised", Jn)):
    c = contrast(X, strata)
    bs = np.empty((a.boot,) + c.shape, dtype=np.float32)
    for b in range(a.boot):
        bs[b] = contrast(X, {k: (rng.choice(w, len(w)), rng.choice(f, len(f))) for k, (w, f) in strata.items()})
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    mx = np.empty(a.perm)
    for k in range(a.perm):
        st = {}
        for p, (w, f) in strata.items():
            al = rng.permutation(np.concatenate([w, f])); st[p] = (al[:len(w)], al[len(w):])
        mx[k] = np.abs(contrast(X, st)).max()
    thr = np.percentile(mx, 95)
    print(f"[{name}] shuffled-label 95th pct of max|contrast| = {thr:.5f}")
    for qi, qn in enumerate(QN):
        for li in range(c.shape[1]):
            for hi_ in range(c.shape[2]):
                rows.append(dict(kind=name, query=qn, layer=li, head=hi_, contrast=c[qi, li, hi_],
                                 ci_lo=lo[qi, li, hi_], ci_hi=hi[qi, li, hi_],
                                 passes_perm=bool(abs(c[qi, li, hi_]) > thr)))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "within_primitive_heads.csv"), index=False)
pd.set_option("display.width", 200)
for name in ("raw", "normalised"):
    s = df[df.kind == name]
    print(f"\n[{name}] heads passing within-primitive threshold: {int(s.passes_perm.sum())} of {len(s)}")
    print(s.reindex(s.contrast.abs().sort_values(ascending=False).index).head(a.top)
          [["query", "layer", "head", "contrast", "ci_lo", "ci_hi", "passes_perm"]].round(5).to_string(index=False))

if a.ranked and os.path.exists(a.ranked):
    rk = pd.read_csv(a.ranked)
    print("\n== Do the step-9 top heads survive here? (same sign + CI excludes 0 = survives) ==")
    for name in ("raw", "normalised"):
        top = rk[rk.kind == name]
        top = top.reindex(top.contrast.abs().sort_values(ascending=False).index).head(a.top)
        m = top[["kind", "query", "layer", "head", "contrast"]].rename(columns={"contrast": "contrast_step9"}).merge(
            df[df.kind == name].rename(columns={"contrast": "contrast_within"}), on=["kind", "query", "layer", "head"])
        m["survives"] = (np.sign(m.contrast_step9) == np.sign(m.contrast_within)) & ((m.ci_lo > 0) | (m.ci_hi < 0))
        print(f"\n[{name}] survivors: {int(m.survives.sum())} of {len(m)}")
        print(m[["query", "layer", "head", "contrast_step9", "contrast_within", "ci_lo", "ci_hi", "survives"]]
              .round(4).to_string(index=False))
print("\nsaved to", a.out)
