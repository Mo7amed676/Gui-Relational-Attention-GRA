"""Step 11: layer sweep. WHERE (in depth) does the answer get decided?

Same transplant as 16_patching.py (steps mode: replace head outputs at the last prompt position and at every
generated token by the twin's own recorded run), but we swap ALL heads of ONE layer at a time (layer_0 ... layer_27),
plus 4-layer windows and the two references (cand_all = the 8 heads of step 10, rand8_0 = random control).
Items: those where the model clicked right on the receiver AND on the twin (so "lands on the twin's target" is
well-defined), taken from the step-10 rows file. list_ordinal is capped (--ordinal_items), everything else is used.

Reading the result: the layer where in_twin jumps from ~0 to high = where the transplanted last-position activity
alone is enough to decide the answer. Info that was already written into the context earlier cannot be undone by
swapping one layer's last-position output, so a flat-zero early curve does NOT mean "nothing happens there".

Run on Kaggle (see cell). Output: <out>/sweep_rows.jsonl (resumable). Summary: --summarise_only FILE.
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


def make_sweep_configs(pt, n_layers=28):
    cfgs = {"cand_all": pt.make_configs()["cand_all"], "rand8_0": pt.make_configs()["rand8_0"]}
    for L in range(n_layers):
        cfgs[f"layer_{L}"] = {L: list(range(pt.NHEADS))}
    for a in range(0, n_layers, 4):
        cfgs[f"win_{a}_{a+3}"] = {L: list(range(pt.NHEADS)) for L in range(a, min(a + 4, n_layers))}
    return cfgs


def select_receivers(pt, rows_file, ordinal_items, seed=0):
    """Receivers (item_id) whose own baseline click AND the twin's baseline click are both correct."""
    rows = pt.load_jsonl(rows_file)
    sib, grp = {}, []
    for r in rows:
        if r.get("kind") == "pair_done":
            bl = [g for g in grp if g.get("config") == "baseline"]
            if len(bl) == 2:
                sib[bl[0]["item_id"]], sib[bl[1]["item_id"]] = bl[1]["item_id"], bl[0]["item_id"]
            grp = []
        else:
            grp.append(r)
    base = {r["item_id"]: r for r in rows if r.get("config") == "baseline"}
    sel = []
    for iid, b in base.items():
        t = sib.get(iid)
        if t is None or t not in base:
            continue
        if pt.inside(b["click"], b["tbox_self"]) and pt.inside(base[t]["click"], base[t]["tbox_self"]):
            sel.append((iid, t, b["primitive"]))
    rng = random.Random(seed)
    ordn = [s for s in sel if s[2] == "list_ordinal"]
    rng.shuffle(ordn)
    keep = [s for s in sel if s[2] != "list_ordinal"] + ordn[:ordinal_items]
    return keep


def summarise(path):
    import pandas as pd
    pt = load_pt()
    rows = [r for r in pt.load_jsonl(path) if r.get("kind") != "pair_done"]
    base = {r["item_id"]: r for r in rows if r.get("config") == "baseline"}
    recs = []
    for r in rows:
        if r.get("config") == "baseline" or r["click"] is None:
            if r.get("config") != "baseline":
                recs.append(dict(item_id=r["item_id"], primitive=r["primitive"], config=r["config"], in_twin=0,
                                 copies=0, in_self=0, moved=np.nan))
            continue
        D = float(np.linalg.norm(pt.centre(r["tbox_self"]) - pt.centre(r["tbox_twin"]))) + 1e-9
        c, s0 = np.array(r["click"]), np.array(r["src_click"])
        b = base.get(r["item_id"])
        recs.append(dict(item_id=r["item_id"], primitive=r["primitive"], config=r["config"],
                         in_twin=int(pt.inside(r["click"], r["tbox_twin"])),
                         in_self=int(pt.inside(r["click"], r["tbox_self"])),
                         copies=float(np.linalg.norm(c - s0) <= 0.25 * D),
                         moved=float(np.linalg.norm(c - np.array(b["click"])) > 0.25 * D) if b and b["click"] else np.nan))
    df = pd.DataFrame(recs)
    if df.empty:
        print("no rows yet"); return
    df["group"] = np.where(df.primitive == "list_ordinal", "list_ordinal", "other")
    print(f"items: {df.item_id.nunique()} (list_ordinal {df[df.group=='list_ordinal'].item_id.nunique()}, "
          f"other {df[df.group=='other'].item_id.nunique()})")
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)

    def key(c):
        if c.startswith("layer_"): return (1, int(c.split("_")[1]))
        if c.startswith("win_"): return (2, int(c.split("_")[1]))
        return (0, 0)
    for g in ("list_ordinal", "other"):
        t = df[df.group == g].groupby("config")[["in_twin", "copies", "in_self", "moved"]].mean().round(3)
        t = t.loc[sorted(t.index, key=key)]
        print(f"\n== {g}: transplant of ALL heads of one layer / 4-layer window / references (steps mode) ==")
        print(t.to_string())
    out = os.path.splitext(path)[0] + "_summary.csv"
    df.groupby(["group", "config"])[["in_twin", "copies", "in_self", "moved"]].mean().to_csv(out)
    print("\nsaved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--tag", default="qwen2_5_vl_7b")
    ap.add_argument("--items", default=None)
    ap.add_argument("--select_from", default="/kaggle/working/patch/qwen2_5_vl_7b/patch_rows.jsonl")
    ap.add_argument("--out", default="/kaggle/working/sweep")
    ap.add_argument("--ordinal_items", type=int, default=30)
    ap.add_argument("--max_new", type=int, default=24)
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
    sel = select_receivers(pt, a.select_from, a.ordinal_items)
    by_pair = {}
    for iid, tid, prim in sel:
        by_pair.setdefault(items[iid]["pair_id"], []).append((iid, tid))
    print(f"selected {len(sel)} receiver items in {len(by_pair)} pairs "
          f"({sum(1 for s in sel if s[2]=='list_ordinal')} list_ordinal)", flush=True)
    SYS = ("You are a GUI grounding assistant. Given a screenshot and an instruction, "
           "respond with ONLY the pixel coordinate to click, formatted exactly as "
           "click(x, y). Do not explain.")
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, "sweep_rows.jsonl")
    done = set()
    if os.path.exists(fn):
        good = pt.load_jsonl(fn)
        pend, keep = [], []
        for r in good:
            pend.append(r)
            if r.get("kind") == "pair_done":
                keep.extend(pend); pend = []
        with open(fn, "w", encoding="utf-8") as fo:
            for r in keep:
                fo.write(json.dumps(r) + "\n")
        done = {r["pair_id"] for r in keep if r.get("kind") == "pair_done"}
    print(f"resuming: {len(done)} pairs done", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.hf_id, torch_dtype=torch.float16, device_map="balanced", attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(a.hf_id)
    tok = processor.tokenizer
    cfgs = make_sweep_configs(pt, len(model.model.layers))
    P = pt.Patcher(model, list(range(len(model.model.layers))))
    f = open(fn, "a", encoding="utf-8")
    t0 = time.time(); n_gen = 0
    todo = [(pid, v) for pid, v in by_pair.items() if pid not in done]
    for i, (pid, recv) in enumerate(todo):
        try:
            ids2 = sorted({x for r_ in recv for x in r_})
            its = {x: items[x] for x in ids2}
            first = its[ids2[0]]
            image = Image.open(os.path.join(ROOT, first["image_path"])).convert("RGB")
            W, H = image.size
            inp, rec, txt, clk = {}, {}, {}, {}
            for x in ids2:
                inp[x] = pt.build_inputs(processor, image, its[x]["instruction"], SYS, model.device)
                P.start_record()
                ids = pt.generate(model, inp[x], a.max_new); n_gen += 1
                rec[x] = {l: list(v) for l, v in P.rec.items()}
                P.off()
                txt[x] = tok.decode(ids, skip_special_tokens=True)
                clk[x] = pt.parse_click(txt[x], inp[x], W, H)
            rows = []
            for x in ids2:
                rows.append(dict(item_id=x, primitive=its[x]["primitive"], config="baseline", mode="-", text=txt[x],
                                 click=clk[x], tbox_self=its[x]["target_bbox"],
                                 tbox_twin=its[[y for y in ids2 if y != x][0]]["target_bbox"]))
            for iid, tid in recv:
                for name, cfg in cfgs.items():
                    P.start_patch(rec[tid], cfg, only_prefill=False)
                    ids = pt.generate(model, inp[iid], a.max_new); n_gen += 1
                    P.off()
                    t = tok.decode(ids, skip_special_tokens=True)
                    rows.append(dict(item_id=iid, primitive=its[iid]["primitive"], config=name, mode="steps", text=t,
                                     click=pt.parse_click(t, inp[iid], W, H), src_click=clk[tid],
                                     tbox_self=its[iid]["target_bbox"], tbox_twin=its[tid]["target_bbox"]))
            rows.append(dict(kind="pair_done", pair_id=pid))
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
        except Exception as e:
            P.off()
            print(f"pair {pid} FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
        if (i + 1) % 5 == 0:
            print(f"{i+1}/{len(todo)} pairs | {n_gen} generations | {(time.time()-t0)/60:.1f} min", flush=True)
    f.close(); P.remove()
    print("DONE sweep", flush=True)
    summarise(fn)


if __name__ == "__main__":
    main()
