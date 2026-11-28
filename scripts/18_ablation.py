"""Step 12: head ABLATION (necessity). Zero the output of chosen heads (at the last position, every decoding step,
same hook as patching 'steps' mode) and see whether the click survives.
Two ways to zero: LASTPOS (same hook as patching: only the last position, every decoding step) and ALLPOS (the heads
are zeroed at EVERY position, prompt included = the strongest, standard ablation; configs ending in _allpos).
Phase A: items the model clicked RIGHT on (from the patching rows file): cand_all, each candidate head alone,
         6 random 8-head sets (same layer mix), all heads of layers 19-21, layer_19/20/21 alone, and the _allpos versions
         of cand_all / rand8 x6 / layers_all.  Question: does the answer break?
Phase B: items the model clicked WRONG on: cand_all, rand8_0 (+ _allpos).  Question: does the wrong click change?
Phase C: items the model clicked RIGHT on: ALL heads of ONE layer zeroed, layer_0 .. layer_27 (last position).  Question:
         which layers are necessary?
Phase D: same as C but zeroed at EVERY position (prompt included): layer_L_allpos.  Covers layers whose heads work at the
         instruction tokens (e.g. layers 14-17 in the attention analysis), which a last-position hook cannot test.
Phase M: mean-ablation controls on the items the model clicked RIGHT on (last position): the 8 heads replaced by their mean output
         (cand_all_mean), 3 random 8-head sets with the same treatment, all other heads of layers 19-21 zeroed or mean-replaced
         (comp_zero, comp_mean), and all heads of layers 19-21 mean-replaced.  Question: does the answer still break when the
         heads are replaced by a typical value instead of zero?  Run through 21_mean_ablation.py.
Rows: <out>/ablation_rows.jsonl (resumable, one pair_done marker per item).  Summary: --summarise_only FILE.
"""
import os, sys, json, glob, time, gc, argparse, random, importlib.util
import numpy as np
try:
    import torch
except ImportError:
    torch = None
HERE = os.path.dirname(os.path.abspath(__file__))


def load_pt():
    for cand in (os.path.join(HERE, "patch.py"), os.path.join(HERE, "16_patching.py")):
        if os.path.exists(cand):
            spec = importlib.util.spec_from_file_location("pt", cand)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
    raise SystemExit("patch.py / 16_patching.py not found next to this script")


def make_cfgs(pt, phase, n_layers=28):
    c = pt.make_configs()
    if phase == "M":
        cand = c["cand_all"]
        comp = {l: [h for h in range(pt.NHEADS) if h not in cand[l]] for l in cand}
        return {"cand_all_mean": cand, "rand8_0_mean": c["rand8_0"], "rand8_1_mean": c["rand8_1"],
                "rand8_2_mean": c["rand8_2"], "comp_zero": comp, "comp_mean": comp,
                "layers_all_mean": c["layers_all"]}
    if phase == "B":
        cfg = {"cand_all": c["cand_all"], "rand8_0": c["rand8_0"]}
        cfg.update({k + "_allpos": v for k, v in list(cfg.items())})
        return cfg
    if phase == "C":
        return {f"layer_{L}": {L: list(range(pt.NHEADS))} for L in range(n_layers)}
    if phase == "D":
        return {f"layer_{L}_allpos": {L: list(range(pt.NHEADS))} for L in range(n_layers)}
    out = {"cand_all": c["cand_all"], "layers_all": c["layers_all"]}
    out.update({k: v for k, v in c.items() if k.startswith("ind_") or k.startswith("rand8_")})
    for L in sorted({l for l, _ in pt.CAND}):
        out[f"layer_{L}"] = {L: list(range(pt.NHEADS))}
    out.update({k + "_allpos": out[k] for k in ["cand_all", "layers_all"] + [f"rand8_{i}" for i in range(6)]})
    return out


class AllPos:
    """Zero chosen heads at EVERY position (prompt and generated tokens) via o_proj pre-hooks."""

    def __init__(self, model, layers):
        self.cfg, self.on, self.handles = {}, False, []
        for l in sorted(set(layers)):
            sa = model.model.layers[l].self_attn
            self.handles.append(sa.o_proj.register_forward_pre_hook(self._make(l, sa.head_dim)))

    def _make(self, l, hd):
        def hook(module, args):
            if not self.on or l not in self.cfg:
                return None
            x = args[0].clone()
            for h in self.cfg[l]:
                x[..., h * hd:(h + 1) * hd] = 0
            return (x,)
        return hook

    def start(self, cfg):
        self.cfg, self.on = cfg, True

    def off(self):
        self.on = False

    def remove(self):
        for h in self.handles:
            h.remove()


def pick_items(pt, rows_file):
    rows = pt.load_jsonl(rows_file)
    base = {r["item_id"]: r for r in rows if r.get("config") == "baseline"}
    right = [i for i, b in base.items() if pt.inside(b["click"], b["tbox_self"])]
    wrong = [i for i, b in base.items() if not pt.inside(b["click"], b["tbox_self"])]
    return base, sorted(right), sorted(wrong)


def summarise(path):
    import pandas as pd
    pt = load_pt()
    rows = [r for r in pt.load_jsonl(path) if r.get("kind") != "item_done"]
    recs = []
    for r in rows:
        if r["config"] == "baseline":
            continue
        c, b = r["click"], r["base_click"]
        D = float(np.linalg.norm(pt.centre(r["tbox_self"]) - pt.centre(r["tbox_twin"]))) + 1e-9
        moved = float(np.linalg.norm(np.array(c) - np.array(b)) > 0.25 * D) if (c and b) else 1.0
        recs.append(dict(item_id=r["item_id"], primitive=r["primitive"], phase=r["phase"], config=r["config"],
                         still_ok=int(pt.inside(c, r["tbox_self"])), moved=moved,
                         broke=int(r["phase"] in ("A", "C", "D", "M") and not pt.inside(c, r["tbox_self"]))))
    df = pd.DataFrame(recs)
    if df.empty:
        print("no rows yet"); return
    df["pos"] = np.where(df.config.str.endswith("_allpos"), "allpos", "lastpos")
    df["base_cfg"] = df.config.str.replace("_allpos", "", regex=False)
    df["cls"] = df.base_cfg.str.replace(r"_\d+(_\d+)?$", "", regex=True)
    df.loc[df.base_cfg == "cand_all", "cls"] = "cand_all"
    df.loc[df.base_cfg == "layers_all", "cls"] = "layers_all"
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    C = df[df.phase == "C"]
    Dd = df[df.phase == "D"]
    A = df[df.phase == "A"]
    print(f"phase A (model was right): {A.item_id.nunique()} items")
    pc = A.groupby(["pos", "cls", "config"])[["still_ok", "broke", "moved"]].mean().reset_index()
    print("\n== A: share of clicks that STAY correct (still_ok) / BREAK / MOVE far, per class (mean over configs) ==")
    print(pc.groupby(["pos", "cls"])[["still_ok", "broke", "moved"]].mean().round(3).to_string())
    sub = A[A.cls.isin(["cand_all", "rand8", "layers_all"])]
    t = sub.groupby(["pos", "primitive", "cls"])[["still_ok", "broke"]].mean().round(3)
    n = sub.groupby(["pos", "primitive", "cls"]).item_id.nunique().rename("items")
    print("\n== A: per primitive ==")
    print(t.join(n).to_string())
    rng = np.random.default_rng(0)
    for pos in ("lastpos", "allpos"):
        pr = A[(A.pos == pos) & A.cls.isin(["cand_all", "rand8"])].groupby(["item_id", "cls"]).broke.mean().unstack().dropna()
        if len(pr) > 5 and {"cand_all", "rand8"} <= set(pr.columns):
            d = (pr["cand_all"] - pr["rand8"]).values
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            print(f"\nbroke cand_all - rand8, {pos} ({len(d)} items): {d.mean():.3f}  95% CI [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]")
    if len(C):
        print(f"\n== C: ALL heads of ONE layer zeroed (last position), {C.item_id.nunique()} items: share that BREAK ==")
        tc = C.groupby("config")[["broke"]].mean().round(3)
        tc = tc.loc[sorted(tc.index, key=lambda c: int(c.split("_")[1]))]
        print(tc.T.to_string())
    if len(Dd):
        print(f"\n== D: ALL heads of ONE layer zeroed at EVERY position, {Dd.item_id.nunique()} items: share that BREAK ==")
        td = Dd.groupby("config")[["broke"]].mean().round(3)
        td = td.loc[sorted(td.index, key=lambda c: int(c.split("_")[1]))]
        print(td.T.to_string())
    M_ = df[df.phase == "M"]
    if len(M_):
        print(f"\n== M (mean-ablation controls, last position), {M_.item_id.nunique()} items: share that BREAK / MOVE far ==")
        print(M_.groupby("config")[["broke", "moved"]].mean().round(3).to_string())
        print("\n-- M per primitive (broke) --")
        print(M_.groupby(["primitive", "config"]).broke.mean().unstack().round(3).to_string())
    B = df[df.phase == "B"]
    if len(B):
        print(f"\nphase B (model was wrong): {B.item_id.nunique()} items")
        print(B.groupby(["pos", "cls"])[["moved"]].mean().round(3).to_string())
    out = os.path.splitext(path)[0] + "_summary.csv"
    df.groupby(["phase", "primitive", "config"])[["still_ok", "broke", "moved"]].mean().to_csv(out)
    print("\nsaved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--tag", default="qwen2_5_vl_7b")
    ap.add_argument("--items", default=None)
    ap.add_argument("--select_from", required=False)
    ap.add_argument("--out", default="/kaggle/working/ablation")
    ap.add_argument("--max_new", type=int, default=24)
    ap.add_argument("--phases", default="A,B,C,D")
    ap.add_argument("--summarise_only", default=None)
    a = ap.parse_args()
    if a.summarise_only:
        summarise(a.summarise_only); return
    pt = load_pt()
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    ITEMS = a.items or glob.glob("/kaggle/input/**/items.jsonl", recursive=True)[0]
    ROOT = os.path.dirname(os.path.dirname(ITEMS))
    items = {}
    for l in open(ITEMS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); items[r["item_id"]] = r
    base, right, wrong = pick_items(pt, a.select_from)
    print(f"items: right {len(right)}, wrong {len(wrong)} (all baseline rows in patching file)", flush=True)
    SYS = ("You are a GUI grounding assistant. Given a screenshot and an instruction, "
           "respond with ONLY the pixel coordinate to click, formatted exactly as "
           "click(x, y). Do not explain.")
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, "ablation_rows.jsonl")
    done = set()
    if os.path.exists(fn):
        good = pt.load_jsonl(fn)
        pend, keep = [], []
        for r in good:
            pend.append(r)
            if r.get("kind") == "item_done":
                keep.extend(pend); pend = []
        with open(fn, "w", encoding="utf-8") as fo:
            for r in keep:
                fo.write(json.dumps(r) + "\n")
        done = {(r["phase"], r["item_id"]) for r in keep if r.get("kind") == "item_done"}
    print(f"resuming: {len(done)} items done", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.hf_id, torch_dtype=torch.float16, device_map="balanced", attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(a.hf_id)
    tok = processor.tokenizer
    nl = len(model.model.layers)
    cfgA, cfgB, cfgC, cfgD = make_cfgs(pt, "A", nl), make_cfgs(pt, "B", nl), make_cfgs(pt, "C", nl), make_cfgs(pt, "D", nl)
    cfgM = make_cfgs(pt, "M", nl)
    layers = sorted({l for c in list(cfgA.values()) + list(cfgB.values()) + list(cfgC.values()) + list(cfgD.values()) + list(cfgM.values()) for l in c})
    P = pt.Patcher(model, layers)
    AP = AllPos(model, layers)
    hid = model.model.layers[layers[0]].self_attn.o_proj.in_features
    zero = {l: [torch.zeros(hid, dtype=torch.float16)] * (a.max_new + 8) for l in layers}
    MEAN = None
    if "M" in a.phases:
        # calibration: mean head output (last position, per decoding step) over 120 random items, normal runs
        import random as _rnd
        _r = _rnd.Random(0); cal_ids = _r.sample(sorted(base), 120)
        sums = {l: {} for l in layers}; cnts = {l: {} for l in layers}
        tc = time.time()
        for j, iid in enumerate(cal_ids):
            it = items[iid]
            image = Image.open(os.path.join(ROOT, it["image_path"])).convert("RGB")
            xx = pt.build_inputs(processor, image, it["instruction"], SYS, model.device)
            P.start_record(); pt.generate(model, xx, a.max_new); P.off()
            for l in layers:
                for s_, v in enumerate(P.rec[l]):
                    v = v.float()
                    sums[l][s_] = sums[l].get(s_, 0) + v; cnts[l][s_] = cnts[l].get(s_, 0) + 1
            if j % 20 == 0:
                print(f"calibration {j}/120 | {(time.time()-tc)/60:.1f} min", flush=True)
        MEAN = {}
        for l in layers:
            top = max(sums[l]) if sums[l] else 0
            lst = []
            for s_ in range(a.max_new + 8):
                k_ = min(s_, top)
                lst.append((sums[l][k_] / cnts[l][k_]).to(torch.float16))
            MEAN[l] = lst
        print("calibration done: mean head outputs computed", flush=True)
    f = open(fn, "a", encoding="utf-8")
    t0 = time.time(); n_gen = 0; k = 0
    plan = []
    if "A" in a.phases: plan += [("A", i, cfgA) for i in right]
    if "C" in a.phases: plan += [("C", i, cfgC) for i in right]
    if "B" in a.phases: plan += [("B", i, cfgB) for i in wrong]
    if "D" in a.phases: plan += [("D", i, cfgD) for i in right]
    if "M" in a.phases: plan += [("M", i, cfgM) for i in right]
    plan = [p for p in plan if (p[0], p[1]) not in done]
    for ph, iid, cfgs in plan:
        k += 1
        try:
            it = items[iid]; b = base[iid]
            image = Image.open(os.path.join(ROOT, it["image_path"])).convert("RGB")
            W, H = image.size
            x = pt.build_inputs(processor, image, it["instruction"], SYS, model.device)
            rows = []
            for name, cfg in cfgs.items():
                if name.endswith("_allpos"):
                    AP.start(cfg)
                else:
                    P.start_patch(MEAN if name.endswith("_mean") else zero, cfg, only_prefill=False)
                ids = pt.generate(model, x, a.max_new); n_gen += 1
                P.off(); AP.off()
                t = tok.decode(ids, skip_special_tokens=True)
                rows.append(dict(item_id=iid, phase=ph, primitive=it["primitive"], config=name, text=t,
                                 click=pt.parse_click(t, x, W, H), base_click=b["click"],
                                 tbox_self=b["tbox_self"], tbox_twin=b["tbox_twin"]))
            rows.append(dict(kind="item_done", phase=ph, item_id=iid))
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
        except Exception as e:
            P.off(); AP.off()
            print(f"item {iid} FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        if k % 10 == 0:
            print(f"{k}/{len(plan)} items | {n_gen} generations | {(time.time()-t0)/60:.1f} min", flush=True)
    f.close(); P.remove(); AP.remove()
    print("DONE ablation", flush=True)
    summarise(fn)


if __name__ == "__main__":
    main()
