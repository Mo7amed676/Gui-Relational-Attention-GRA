#!/usr/bin/env python3
"""Step 13: summarise every finished result file (patching, layer sweep, ablation) for the three Qwen2.5-VL-architecture
models.  Downloads the small result files from the private Hugging Face dataset, merges the ablation files per model
(de-duplicated on (phase, item_id, config)), and prints / saves the summaries produced by 16_patching.py and
18_ablation.py plus a layer-sweep table.

Usage (from the project root):
    set HF_TOKEN=...            (or just run; the script asks for it, input hidden, nothing is stored)
    python scripts/19_summarise_results.py
    python scripts/19_summarise_results.py --no_download        # reuse files already in runs/hf_results

Raw files go to runs/hf_results (git-ignored); the text report goes to results/summary_report.txt.
CPU only. Needs: pandas, numpy, huggingface_hub (only for the download).
"""
import argparse, getpass, importlib.util, io, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = {"Qwen2.5-VL-7B": "qwen2_5_vl_7b", "UI-TARS-1.5-7B": "ui_tars_1_5_7b", "GTA1-7B": "gta1_7b"}
N_PAIRS = 497


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def download(repo, out, token):
    from huggingface_hub import HfApi, hf_hub_download
    names = [f.path for f in HfApi(token=token).list_repo_tree(repo, repo_type="dataset")
             if f.path.endswith((".jsonl", ".txt"))]
    for n in names:
        hf_hub_download(repo, n, repo_type="dataset", token=token, local_dir=out, force_download=True)
    return names


def merge_ablation(pt, out, tag):
    seen = {}
    for f in sorted(os.listdir(out)):
        if f.startswith("ablation_rows_" + tag) and f.endswith(".jsonl") and "MERGED" not in f:
            for r in pt.load_jsonl(os.path.join(out, f)):
                if "config" in r:
                    seen[(r["phase"], r["item_id"], r["config"])] = r
    if not seen:
        return None
    path = os.path.join(out, "ablation_MERGED_%s.jsonl" % tag)
    with open(path, "w", encoding="utf-8") as fh:
        for r in seen.values():
            fh.write(json.dumps(r) + "\n")
    return path


def inside(c, b):
    return c is not None and b is not None and b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]


def sweep_summary(pt, path):
    import pandas as pd
    rows = [r for r in pt.load_jsonl(path) if "config" in r]
    recs = []
    for r in rows:
        if r["config"] == "baseline" or r["click"] is None:
            continue
        sc = r.get("src_click")
        recs.append(dict(config=r["config"], mode=r["mode"], in_twin=int(inside(r["click"], r["tbox_twin"])),
                         src_ok=int(inside(sc, r["tbox_twin"])) if sc else -1))
    df = pd.DataFrame(recs)
    if df.empty:
        print("no sweep rows"); return
    d = df[df.src_ok == 1] if (df.src_ok == 1).any() else df
    t = d.groupby(["mode", "config"]).in_twin.agg(["mean", "count"]).round(3)
    def order(c):
        if c.startswith("layer_"): return (0, int(c.split("_")[1]))
        if c.startswith("win_"): return (1, int(c.split("_")[1]))
        return (2, 0)
    t["o"] = [order(c) for _, c in t.index]
    t = t.sort_values(["mode", "o"]).drop(columns="o")
    pd.set_option("display.max_rows", 500); pd.set_option("display.width", 200)
    print("share of patched clicks that land on the twin target (source click correct only):")
    print(t.to_string())


def progress(pt, out, tag):
    import collections
    pr = pt.load_jsonl(os.path.join(out, "patch_rows_%s.jsonl" % tag))
    print("patching: %d / %d pairs done" % (sum(1 for r in pr if r.get("kind") == "pair_done"), N_PAIRS))
    sp = os.path.join(out, "sweep_rows_%s.jsonl" % tag)
    sw = pt.load_jsonl(sp) if os.path.exists(sp) else []
    print("sweep   : %d pairs done" % sum(1 for r in sw if r.get("kind") == "pair_done"))
    m = merge_ablation(pt, out, tag)
    if m:
        c = collections.defaultdict(set)
        for r in pt.load_jsonl(m):
            c[r["phase"]].add(r["item_id"])
        print("ablation items per phase:", {k: len(v) for k, v in sorted(c.items())})
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("HF_REPO", "Mohamedd123321/gui-attention-outputs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "hf_results"))
    ap.add_argument("--report", default=os.path.join(ROOT, "results", "summary_report.txt"))
    ap.add_argument("--no_download", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    buf = io.StringIO()

    class Tee:
        def write(self, s): sys.__stdout__.write(s); buf.write(s)
        def flush(self): sys.__stdout__.flush()

    if not a.no_download:
        tok = os.environ.get("HF_TOKEN") or getpass.getpass("HF token (hidden): ").strip()
        print("downloading ...")
        print("got", len(download(a.repo, a.out, tok)), "files")
    pt = load(os.path.join(HERE, "16_patching.py"), "pt16")
    ac = load(os.path.join(HERE, "18_ablation.py"), "ac18")
    sys.stdout = Tee()
    for label, tag in MODELS.items():
        print("\n" + "=" * 100 + "\n" + label + "\n" + "=" * 100)
        m = progress(pt, a.out, tag)
        pp = os.path.join(a.out, "patch_rows_%s.jsonl" % tag)
        if os.path.exists(pp):
            print("\n---- PATCHING ----")
            try: pt.summarise_rows(pp)
            except Exception as e: print("patching summary failed:", repr(e))
        sp = os.path.join(a.out, "sweep_rows_%s.jsonl" % tag)
        if os.path.exists(sp):
            print("\n---- LAYER SWEEP ----")
            try: sweep_summary(pt, sp)
            except Exception as e: print("sweep summary failed:", repr(e))
        if m:
            print("\n---- ABLATION ----")
            try: ac.summarise(m)
            except Exception as e: print("ablation summary failed:", repr(e))
    sys.stdout = sys.__stdout__
    with open(a.report, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print("\nsaved", a.report)


if __name__ == "__main__":
    main()
