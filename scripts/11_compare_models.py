"""Step 6: base vs GUI-tuned models, per relation, with image-level bootstrap CIs.
Usage: python scripts/11_compare_models.py --dir results --base qwen2_5_vl_7b_t4_fp16
Reads every *_t4_fp16.jsonl in --dir. Writes results/compare_models.csv and prints a summary."""
import argparse, glob, json, os, math
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
ap.add_argument("--base", default="qwen2_5_vl_7b_t4_fp16")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
rng = np.random.default_rng(0)

def inside(xy, b):
    return xy is not None and b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3]
def center(b): return ((b[0]+b[2])/2, (b[1]+b[3])/2)

recs = {}
for p in sorted(glob.glob(os.path.join(a.dir, "*_t4_fp16.jsonl"))):
    name = os.path.basename(p)[:-6]
    d = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); d[r["item_id"]] = r
    recs[name] = d
    print(f"{name}: {len(d)} items")
assert a.base in recs, f"base '{a.base}' not found; have {list(recs)}"

common = set.intersection(*[set(d) for d in recs.values()])
print("common items:", len(common))
rows = []
for m, d in recs.items():
    for i in common:
        r = d[i]
        rows.append(dict(model=m, item_id=i, pair_id=r["pair_id"], primitive=r["primitive"],
            source=r["source"], image=r["image_path"], ok=int(inside(r["pred_xy"], r["target_bbox"])),
            pred=r["pred_xy"], tc=center(r["target_bbox"])))
df = pd.DataFrame(rows)
df["relation"] = [recs[m][i]["relation"] for m, i in zip(df.model, df.item_id)]
df["group_all"] = "all"

def groups(d):
    yield "all", "all", d
    for col in ("primitive", "source", "relation"):
        for g, s in d.groupby(col): yield col, g, s
    for (pr, so), s in d.groupby(["primitive", "source"]): yield "primitive@source", f"{pr}@{so}", s

def boot_by_image(values_by_img, fn, n):
    imgs = list(values_by_img); out = []
    for _ in range(n):
        pick = rng.choice(len(imgs), len(imgs))
        out.append(fn([values_by_img[imgs[k]] for k in pick]))
    return np.percentile(out, [2.5, 97.5])

out = []
base = df[df.model == a.base].set_index("item_id")
for m in recs:
    cur = df[df.model == m]
    for kind, g, s in groups(cur):
        per = {im: x.ok.values for im, x in s.groupby("image")}
        acc = s.ok.mean()
        lo, hi = boot_by_image(per, lambda L: np.concatenate(L).mean(), a.boot)
        row = dict(model=m, kind=kind, group=g, n=len(s), acc=acc, ci_lo=lo, ci_hi=hi)
        if m != a.base:
            b = base.loc[s.item_id, "ok"].values
            diff = s.ok.values - b
            sd = pd.Series(diff, index=s.image.values)
            perd = {im: x.values for im, x in sd.groupby(level=0)}
            dlo, dhi = boot_by_image(perd, lambda L: np.concatenate(L).mean(), a.boot)
            row.update(diff_vs_base=diff.mean(), diff_lo=dlo, diff_hi=dhi,
                       gained=int((diff == 1).sum()), lost=int((diff == -1).sum()))
        out.append(row)

# twin consistency (pairs where both items present and both parsed)
tw = []
for m in recs:
    cur = df[df.model == m]
    for pid, s in cur.groupby("pair_id"):
        if len(s) != 2 or any(p is None for p in s.pred): continue
        (p1, p2), (t1, t2) = list(s.pred), list(s.tc)
        dt = math.dist(t1, t2); dp = math.dist(p1, p2)
        tw.append(dict(model=m, pair_id=pid, primitive=s.primitive.iloc[0], source=s.source.iloc[0],
                       same=int(dp <= 0.25*dt), both=int(s.ok.sum() == 2), n_ok=int(s.ok.sum())))
tw = pd.DataFrame(tw)
tw_imgs = df.drop_duplicates("pair_id").set_index("pair_id").image
tw["image"] = tw.pair_id.map(tw_imgs)
def twin_ci(x, col):
    per = {im: g[col].values for im, g in x.groupby("image")}
    return boot_by_image(per, lambda L: np.concatenate(L).mean(), a.boot)
btw = tw[tw.model == a.base].set_index("pair_id")
for m, s_ in tw.groupby("model"):
    for kind, g, x in [("twin_all", "all", s_)] + [("twin_primitive", k, v) for k, v in s_.groupby("primitive")]:
        lo, hi = twin_ci(x, "same")
        row = dict(model=m, kind=kind, group=g, n=len(x), same_click=x.same.mean(), same_lo=lo, same_hi=hi,
                   both_correct=x.both.mean(), same_given_both_wrong=x[x.n_ok == 0].same.mean())
        if m != a.base:
            xx = x[x.pair_id.isin(btw.index)].copy()
            xx["d"] = xx.same.values - btw.loc[xx.pair_id, "same"].values
            dlo, dhi = twin_ci(xx, "d")
            row.update(same_diff_vs_base=xx.d.mean(), same_diff_lo=dlo, same_diff_hi=dhi)
        out.append(row)
res = pd.DataFrame(out)
res.to_csv(os.path.join(a.dir, "compare_models.csv"), index=False)

pd.set_option("display.width", 200, "display.max_rows", 200)
print("\n== overall accuracy ==")
print(res[(res.kind == "all")][["model", "n", "acc", "ci_lo", "ci_hi", "diff_vs_base", "diff_lo", "diff_hi", "gained", "lost"]].round(3).to_string(index=False))
print("\n== per primitive: acc and diff vs base ==")
print(res[res.kind == "primitive"][["model", "group", "n", "acc", "diff_vs_base", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
print("\n== twin consistency ==")
print(res[res.kind == "twin_all"][["model", "n", "same_click", "same_lo", "same_hi", "same_diff_vs_base", "same_diff_lo", "same_diff_hi"]].round(3).to_string(index=False))
print("\n== twin same_click per primitive (CI by image; diff = tuned - base, negative = more distinct clicks) ==")
print(res[res.kind == "twin_primitive"][["model", "group", "n", "same_click", "same_lo", "same_hi", "same_diff_vs_base", "same_diff_lo", "same_diff_hi"]].round(3).to_string(index=False))
print("\nsaved:", os.path.join(a.dir, "compare_models.csv"))
