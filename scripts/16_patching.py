"""Step 10: activation patching of attention heads in Qwen2.5-VL-architecture models (runtime only, no training).

Question: are the candidate heads (found in steps 8-9) CAUSALLY carrying the relation word?
Test: for a twin pair (A,B) = same image, two instructions with different targets Ta, Tb.
  Run A normally -> click. Then run A again, but in chosen heads replace A's head output (at the last prompt
  position, and optionally at every decoding step) by B's head output. If those heads carry the relation, the click
  should move toward Tb. Same swap in RANDOM heads from the same layers is the control.
Only items the model already gets right are patched (so "moved away / to twin target" is meaningful).

Head output = the input of o_proj sliced per head: o_proj input is [head0 | head1 | ...], head_dim each.

Modes:  prefill = patch only the last prompt position (the position measured in steps 8-9)
        steps   = patch the last prompt position AND every generated token (twin's own greedy run is the source)
Configs: cand_all (all candidate heads together), ind_L_H (each candidate alone), rand8_k (random sets with the
         same layer mix), rand1_i (one random head per candidate, same layer), layers_all (every head of the
         candidate layers = upper bound).

Run on Kaggle (see cell). Output rows: <out>/<tag>/patch_rows.jsonl (resumable). Summary: --summarise_only FILE.
"""
import os, re, sys, json, glob, time, gc, argparse, random
import numpy as np
try:
    import torch
except ImportError:          # summarise-only on a machine without torch
    torch = None

CAND = [(19, 15), (19, 17), (19, 22), (19, 23), (20, 21), (20, 27), (20, 23), (21, 5)]
NHEADS = 28
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


# ---------------------------------------------------------------- hooks
class Patcher:
    """Pre-hooks on o_proj of the chosen layers. mode: off | record | patch."""

    def __init__(self, model, layers):
        self.layers = sorted(set(layers))
        self.mode = "off"
        self.step = {l: 0 for l in self.layers}
        self.rec = {l: [] for l in self.layers}      # per layer: list over calls of (hidden,) vector at last position
        self.src = None                               # cache to read from (same structure as rec)
        self.cfg = {}                                 # layer -> list of heads to patch
        self.only_prefill = True
        self.handles = []
        dec = model.model
        for l in self.layers:
            sa = dec.layers[l].self_attn
            self.handles.append(sa.o_proj.register_forward_pre_hook(self._make(l, sa.head_dim)))

    def _make(self, l, hd):
        def hook(module, args):
            x = args[0]
            s = self.step[l]
            self.step[l] += 1
            if self.mode == "record":
                self.rec[l].append(x[0, -1].detach().to("cpu", torch.float16).clone())
            elif self.mode == "patch" and l in self.cfg and (s == 0 or not self.only_prefill):
                src = self.src[l]
                if s < len(src):
                    x = x.clone()
                    v = src[s].to(x.device, x.dtype)
                    for h in self.cfg[l]:
                        x[0, -1, h * hd:(h + 1) * hd] = v[h * hd:(h + 1) * hd]
                    return (x,)
            return None
        return hook

    def reset(self):
        self.step = {l: 0 for l in self.layers}

    def start_record(self):
        self.rec = {l: [] for l in self.layers}
        self.mode = "record"; self.reset()

    def start_patch(self, src, cfg, only_prefill):
        self.src, self.cfg, self.only_prefill = src, cfg, only_prefill
        self.mode = "patch"; self.reset()

    def off(self):
        self.mode = "off"; self.reset()

    def remove(self):
        for h in self.handles:
            h.remove()


# ---------------------------------------------------------------- model helpers
def build_inputs(processor, image, instruction, system_prompt, device):
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": [{"type": "image", "image": image},
                                              {"type": "text", "text": instruction}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[image], return_tensors="pt").to(device)


@torch.no_grad()
def generate(model, inputs, max_new):
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return out[0, inputs["input_ids"].shape[1]:]


def parse_click(text, inputs, W, H, patch=14):
    """Pixel click in ORIGINAL image coordinates (model coordinates live in the resized image)."""
    nums = NUM_RE.findall(text)
    if len(nums) < 2:
        return None
    x, y = float(nums[0]), float(nums[1])
    _, gh, gw = inputs["image_grid_thw"][0].tolist()
    return [x * W / (gw * patch), y * H / (gh * patch)]


def inside(xy, b):
    return xy is not None and b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3]


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def make_configs(seed=0):
    """Ordered dict name -> {layer: [heads]}."""
    rng = random.Random(seed)
    layers = sorted({l for l, _ in CAND})
    cand = {l: [h for ll, h in CAND if ll == l] for l in layers}
    pool = {l: [h for h in range(NHEADS) if h not in cand[l]] for l in layers}
    cfgs = {"cand_all": cand,
            "layers_all": {l: list(range(NHEADS)) for l in layers}}
    for k in range(6):
        cfgs[f"rand8_{k}"] = {l: rng.sample(pool[l], len(cand[l])) for l in layers}
    for l, h in CAND:
        cfgs[f"ind_{l}_{h}"] = {l: [h]}
    for i, (l, h) in enumerate(CAND):
        cfgs[f"rand1_{i}"] = {l: [rng.choice(pool[l])]}
    return cfgs


def load_jsonl(path):
    """Read a jsonl file, skipping a truncated/corrupt line (an upload can catch the file mid-write)."""
    out = []
    for l in open(path, encoding="utf-8"):
        if l.strip():
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


# ---------------------------------------------------------------- summary (laptop or Kaggle)
def summarise_rows(path, ref_preds=None):
    import pandas as pd
    rows = load_jsonl(path)
    base = {r["item_id"]: r for r in rows if r.get("config") == "baseline"}
    pat = [r for r in rows if r.get("config") not in ("baseline", None) and r.get("kind") != "pair_done"]
    if ref_preds and os.path.exists(ref_preds):
        ref = {}
        for l in open(ref_preds, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); ref[r["item_id"]] = r
        agree, n = 0, 0
        for iid, b in base.items():
            if iid in ref and ref[iid]["pred_xy"] is not None and b["click"] is not None:
                n += 1
                agree += int(inside(ref[iid]["pred_xy"], b["tbox_self"]) == inside(b["click"], b["tbox_self"]))
        print(f"baseline correctness agrees with saved predictions on {agree}/{n} items")
    recs = []
    for r in pat:
        b = base.get(r["item_id"])
        if b is None or b["click"] is None:
            continue
        cs, ct = centre(r["tbox_self"]), centre(r["tbox_twin"])
        D = float(np.linalg.norm(cs - ct)) + 1e-9
        c = r["click"]
        if c is None:
            recs.append(dict(r, in_self=0, in_twin=0, shift=np.nan, moved=np.nan, valid=0))
            continue
        d_b = float(np.linalg.norm(np.array(b["click"]) - ct))
        d_p = float(np.linalg.norm(np.array(c) - ct))
        moved = float(np.linalg.norm(np.array(c) - np.array(b["click"]))) > 0.25 * D
        recs.append(dict(item_id=r["item_id"], primitive=r["primitive"], config=r["config"], mode=r["mode"],
                         in_self=int(inside(c, r["tbox_self"])), in_twin=int(inside(c, r["tbox_twin"])),
                         shift=(d_b - d_p) / D, moved=float(moved), valid=1))
    df = pd.DataFrame(recs)
    if df.empty:
        print("no patched rows yet"); return None
    # twin's own baseline click (the source of the transplanted activations), found by matching target boxes
    sib, grp = {}, []                      # rows of one pair sit between two "pair_done" markers
    for r in rows:
        if r.get("kind") == "pair_done":
            bl = [g for g in grp if g.get("config") == "baseline"]
            if len(bl) == 2:
                sib[bl[0]["item_id"]], sib[bl[1]["item_id"]] = bl[1], bl[0]
            grp = []
        else:
            grp.append(r)
    raw = {(r["item_id"], r["config"], r["mode"]): r for r in pat}
    srcs, copies, pairkey = [], [], []
    for _, x in df.iterrows():
        r = raw[(x.item_id, x.config, x["mode"])]
        sb = sib.get(x.item_id)
        D = float(np.linalg.norm(centre(r["tbox_self"]) - centre(r["tbox_twin"]))) + 1e-9
        sc = sb["click"] if sb else None
        srcs.append(int(inside(sc, r["tbox_twin"])) if sc else -1)
        copies.append(float(np.linalg.norm(np.array(r["click"]) - np.array(sc)) <= 0.25 * D) if (sc and r["click"]) else np.nan)
        pairkey.append("|".join(sorted([x.item_id, sb["item_id"] if sb else ""])))
    df["src_ok"], df["copies_src"], df["pair"] = srcs, copies, pairkey
    df["cls"] = df.config.str.replace(r"_\d+(_\d+)?$", "", regex=True)
    df.loc[df.config == "cand_all", "cls"] = "cand_all"
    df.loc[df.config == "layers_all", "cls"] = "layers_all"
    print(f"patched items: {df.item_id.nunique()} | rows: {len(df)}")
    pd.set_option("display.width", 200)
    cols = ["in_self", "in_twin", "moved", "shift"]
    # per-config means first, then class-level mean/max over configs (so random sets are compared as sets)
    pc = df.groupby(["mode", "cls", "config"])[cols].mean().reset_index()
    agg = pc.groupby(["mode", "cls"])[cols].agg(["mean", "max"]).round(3)
    n_items = df.groupby(["mode", "cls"]).item_id.nunique()
    print("\n== all patched items: share of clicks that STAY on own target (in_self), LAND on twin target (in_twin),"
          "\n   MOVE far (moved), mean normalised shift toward twin target (shift: 0 = none, 1 = full) ==")
    print(agg.to_string())
    print("\n== per primitive: cand_all vs mean of rand8 sets (in_twin / moved) ==")
    sub = df[df.cls.isin(["cand_all", "rand8"])]
    t = sub.groupby(["mode", "primitive", "cls"])[["in_twin", "moved", "shift"]].mean().round(3)
    n = sub.groupby(["mode", "primitive", "cls"]).item_id.nunique().rename("items")
    print(t.join(n).to_string())
    # ---- does the transplant land on the twin's target only when the twin's OWN click was right? (steps mode)
    st = df[(df["mode"] == "steps") & df.cls.isin(["cand_all", "rand8", "layers_all"])]
    print("\n== steps mode, split by whether the twin's own (source) click was correct ==")
    print("   in_twin = lands in twin target | copies_src = lands near the twin's own click (<=0.25 x target distance)")
    g = st.groupby(["src_ok", "cls"])[["in_twin", "copies_src", "moved"]].mean().round(3)
    g = g.join(st.groupby(["src_ok", "cls"]).item_id.nunique().rename("items"))
    print(g.to_string())
    ok1 = st[(st.src_ok == 1) & (st.cls.isin(["cand_all", "rand8"]))]
    if len(ok1):
        print("\n== steps mode, source click correct: per primitive ==")
        t2 = ok1.groupby(["primitive", "cls"])[["in_twin", "copies_src", "moved"]].mean().round(3)
        t2 = t2.join(ok1.groupby(["primitive", "cls"]).item_id.nunique().rename("items"))
        print(t2.to_string())
        # bootstrap over twin pairs: cand_all minus rand8 (in_twin), source correct only
        rng = np.random.default_rng(0)
        pr = ok1.groupby(["pair", "cls"]).in_twin.mean().unstack()
        pr = pr.dropna()
        if len(pr) > 5:
            d = (pr["cand_all"] - pr["rand8"]).values
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            print(f"\nin_twin cand_all - rand8 (source correct, {len(d)} pairs): {d.mean():.3f}  95% CI "
                  f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
    out = os.path.splitext(path)[0] + "_summary.csv"
    pc.to_csv(out, index=False)
    print("\nsaved", out)
    return df


# ---------------------------------------------------------------- main run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--tag", default="qwen2_5_vl_7b")
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", default="/kaggle/working/patch")
    ap.add_argument("--max_items_per_prim", type=int, default=500)
    ap.add_argument("--cap_ordinal", type=int, default=500, help="cap for list_ordinal (500 = no cap)")
    ap.add_argument("--limit_pairs", type=int, default=0)
    ap.add_argument("--modes", default="prefill,steps")
    ap.add_argument("--max_new", type=int, default=24)
    ap.add_argument("--summarise_only", default=None)
    ap.add_argument("--ref_preds", default=None)
    a = ap.parse_args()
    if a.summarise_only:
        summarise_rows(a.summarise_only, a.ref_preds); return
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    ITEMS = a.items or glob.glob("/kaggle/input/**/items.jsonl", recursive=True)[0]
    ROOT = os.path.dirname(os.path.dirname(ITEMS))
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    skip = set("""ui_vision-131-1 ui_vision-313-1 ui_vision-131-0 ui_vision-130-1 ui_vision-129-1
    ui_vision-129-0 ui_vision-312-0 ui_vision-128-0 ui_vision-130-0 ui_vision-128-1
    ui_vision-313-0 ui_vision-312-1""".split())
    pairs = {}
    for it in items:
        if it["item_id"] not in skip:
            pairs.setdefault(it["pair_id"], []).append(it)
    pairs = [v for v in pairs.values() if len(v) == 2]
    random.Random(0).shuffle(pairs)
    if a.limit_pairs:
        pairs = pairs[:a.limit_pairs]
    SYS = ("You are a GUI grounding assistant. Given a screenshot and an instruction, "
           "respond with ONLY the pixel coordinate to click, formatted exactly as "
           "click(x, y). Do not explain.")
    out_dir = os.path.join(a.out, a.tag); os.makedirs(out_dir, exist_ok=True)
    fn = os.path.join(out_dir, "patch_rows.jsonl")
    done_pairs, count = set(), {}
    if os.path.exists(fn):
        # keep only complete lines; drop a truncated tail and any rows of a pair without its pair_done marker
        good = load_jsonl(fn)
        pend, keep = [], []
        for r in good:
            pend.append(r)
            if r.get("kind") == "pair_done":
                keep.extend(pend); pend = []
        with open(fn, "w", encoding="utf-8") as fo:
            for r in keep:
                fo.write(json.dumps(r) + "\n")
        for r in keep:
            if r.get("kind") == "pair_done":
                done_pairs.add(r["pair_id"])
            elif r.get("config") == "cand_all" and r["mode"] == a.modes.split(",")[0]:
                count[r["primitive"]] = count.get(r["primitive"], 0) + 1
    print(f"resuming: {len(done_pairs)} pairs done, patched items per primitive {count}", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.hf_id, torch_dtype=torch.float16, device_map="balanced", attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(a.hf_id)
    tok = processor.tokenizer
    cfgs = make_configs()
    P = Patcher(model, sorted({l for c in cfgs.values() for l in c}))
    modes = a.modes.split(",")
    f = open(fn, "a", encoding="utf-8")
    t0 = time.time(); n_gen = 0

    def run_clean(inputs, record):
        if record:
            P.start_record()
        else:
            P.off()
        ids = generate(model, inputs, a.max_new)
        P.off()
        return tok.decode(ids, skip_special_tokens=True)

    for i, pr in enumerate(pairs):
        if pr[0]["pair_id"] in done_pairs:
            continue
        prim = pr[0]["primitive"]
        cap = a.cap_ordinal if prim == "list_ordinal" else a.max_items_per_prim
        if count.get(prim, 0) >= cap:
            continue
        try:
            image = Image.open(os.path.join(ROOT, pr[0]["image_path"])).convert("RGB")
            W, H = image.size
            inp, rec, txt, clk = [], [], [], []
            for it in pr:
                x = build_inputs(processor, image, it["instruction"], SYS, model.device)
                t = run_clean(x, record=True); n_gen += 1
                inp.append(x); rec.append({l: list(v) for l, v in P.rec.items()}); txt.append(t)
                clk.append(parse_click(t, x, W, H))
            rows = []
            for j, it in enumerate(pr):
                rows.append(dict(item_id=it["item_id"], primitive=prim, config="baseline", mode="-", text=txt[j],
                                 click=clk[j], tbox_self=it["target_bbox"], tbox_twin=pr[1 - j]["target_bbox"]))
            for j, it in enumerate(pr):                         # j = receiving item, 1-j = source (twin)
                if count.get(prim, 0) >= cap or not inside(clk[j], it["target_bbox"]):
                    continue
                for mode in modes:
                    for name, cfg in cfgs.items():
                        P.start_patch(rec[1 - j], cfg, only_prefill=(mode == "prefill"))
                        ids = generate(model, inp[j], a.max_new); n_gen += 1
                        P.off()
                        t = tok.decode(ids, skip_special_tokens=True)
                        rows.append(dict(item_id=it["item_id"], primitive=prim, config=name, mode=mode, text=t,
                                         click=parse_click(t, inp[j], W, H), tbox_self=it["target_bbox"],
                                         tbox_twin=pr[1 - j]["target_bbox"]))
                count[prim] = count.get(prim, 0) + 1
            rows.append(dict(kind="pair_done", pair_id=pr[0]["pair_id"]))
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
        except Exception as e:
            P.off()
            print(f"pair {pr[0]['pair_id']} FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(pairs)} pairs | patched items {count} | {n_gen} generations | "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)
    f.close(); P.remove()
    print("DONE patching", flush=True)
    summarise_rows(fn)


if __name__ == "__main__":
    main()
