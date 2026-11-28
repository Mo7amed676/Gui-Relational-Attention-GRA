#!/usr/bin/env python3
"""Step 14: per-primitive results with 95% bootstrap CIs, synthetic arm vs real (ui_vision) arm.

Reads the files downloaded by 19_summarise_results.py (runs/hf_results) and writes results/per_primitive_ci.csv.
  * patching (steps mode, twin's own click correct): share of clicks that land on the twin target, cand_all vs rand8.
    CIs resample twin pairs (cluster bootstrap).
  * ablation phase A (model was right), last position and all positions: share of answers that break, cand_all vs rand8.
    CIs resample items.
The arm is read from the item id ("synthetic-..." vs everything else = real, ui_vision).
CPU only.  Usage:  python scripts/20_per_primitive_ci.py [--dir runs/hf_results] [--out results/per_primitive_ci.csv]
"""
import argparse, contextlib, importlib.util, io, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = {"Qwen": "qwen2_5_vl_7b", "UI-TARS": "ui_tars_1_5_7b", "GTA1": "gta1_7b"}
rng = np.random.default_rng(0)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


def boot(clusters, B=2000):
    cl = [np.asarray(v, float) for v in clusters]
    n = len(cl)
    if n == 0:
        return np.nan, np.nan, np.nan
    m = np.concatenate(cl).mean()
    bs = [np.concatenate([cl[i] for i in rng.integers(0, n, n)]).mean() for _ in range(B)]
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def arm(item_id):
    return "synthetic" if str(item_id).startswith("synthetic") else "real"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "runs", "hf_results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "per_primitive_ci.csv"))
    a = ap.parse_args()
    pt = load(os.path.join(HERE, "16_patching.py"), "pt16")
    out = []
    for name, tag in MODELS.items():
        p = os.path.join(a.dir, f"patch_rows_{tag}.jsonl")
        if not os.path.exists(p):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            df = pt.summarise_rows(p)
        st = df[(df["mode"] == "steps") & (df.src_ok == 1) & (df.cls.isin(["cand_all", "rand8"]))].copy()
        st["arm"] = st.item_id.map(arm)
        groups = list(st.groupby(["primitive", "arm"])) + [(("ALL", x), st if x == "ALL" else st[st.arm == x]) for x in ("synthetic", "real", "ALL")]
        for (prim, ar), g in groups:
            c, r = g[g.cls == "cand_all"], g[g.cls == "rand8"]
            if c.empty:
                continue
            m, lo, hi = boot([x.in_twin.values for _, x in c.groupby("pair")])
            out.append(dict(model=name, test="patch_in_twin(src correct)", primitive=prim, arm=ar,
                            n_items=c.item_id.nunique(), cand_all=m, ci_lo=lo, ci_hi=hi, rand8=r.in_twin.mean()))
        seen = {}
        for f in sorted(os.listdir(a.dir)):
            if f.startswith("ablation_rows_" + tag) and f.endswith(".jsonl") and "MERGED" not in f:
                for r in pt.load_jsonl(os.path.join(a.dir, f)):
                    if "config" in r:
                        seen[(r["phase"], r["item_id"], r["config"])] = r
        recs = []
        for (ph, i, c), r in seen.items():
            if ph != "A":
                continue
            base = c.replace("_allpos", "")
            cls = "cand_all" if base == "cand_all" else "rand8" if base.startswith("rand8") else None
            if cls:
                recs.append(dict(item=i, primitive=r["primitive"], arm=arm(i), pos="allpos" if c.endswith("_allpos") else "lastpos",
                                 cls=cls, broke=int(not pt.inside(r["click"], r["tbox_self"]))))
        ab = pd.DataFrame(recs)
        if ab.empty:
            continue
        for pos in ("lastpos", "allpos"):
            d = ab[ab.pos == pos]
            groups = list(d.groupby(["primitive", "arm"])) + [(("ALL", x), d if x == "ALL" else d[d.arm == x]) for x in ("synthetic", "real", "ALL")]
            for (prim, ar), g in groups:
                c, r = g[g.cls == "cand_all"], g[g.cls == "rand8"]
                if c.empty:
                    continue
                m, lo, hi = boot([np.array([v]) for v in c.broke.values])
                out.append(dict(model=name, test=f"ablation_A_broke({pos})", primitive=prim, arm=ar,
                                n_items=c.item.nunique(), cand_all=m, ci_lo=lo, ci_hi=hi, rand8=r.broke.mean()))
    R = pd.DataFrame(out).round(3)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    R.to_csv(a.out, index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    for t in R.test.unique():
        print("\n#####", t)
        print(R[R.test == t].drop(columns="test").to_string(index=False))
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
