#!/usr/bin/env python3
"""Draw the README figures from the downloaded result files (runs/hf_results) -> docs/figures/*.png.  CPU only; needs matplotlib.
Usage: python scripts/make_figures.py   (after 19_summarise_results.py and 20_per_primitive_ci.py)"""
import importlib.util, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DIR = os.path.join(ROOT, "runs", "hf_results"); OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)
OR, GR, BG, FG = "#FF7900", "#8C8C8C", "#111111", "#EEEEEE"
spec = importlib.util.spec_from_file_location("pt16", os.path.join(HERE, "16_patching.py"))
pt = importlib.util.module_from_spec(spec); sys.modules["pt16"] = pt; spec.loader.exec_module(pt)


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_color(GR)
    ax.tick_params(colors=FG); ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG); ax.title.set_color(FG)


def sweep(tag):
    rows = [r for r in pt.load_jsonl(os.path.join(DIR, f"sweep_rows_{tag}.jsonl")) if "config" in r]
    recs = []
    for r in rows:
        if r["config"].startswith("layer_") and r["click"] is not None and r.get("src_click"):
            if pt.inside(r["src_click"], r["tbox_twin"]):
                recs.append((int(r["config"].split("_")[1]), int(pt.inside(r["click"], r["tbox_twin"]))))
    d = pd.DataFrame(recs, columns=["layer", "v"]).groupby("layer").v.mean()
    return d.reindex(range(28))


fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=BG)
for tag, lab, col in (("qwen2_5_vl_7b", "Qwen2.5-VL-7B", OR), ("ui_tars_1_5_7b", "UI-TARS-1.5-7B", "#4CC3FF")):
    d = sweep(tag); ax.plot(d.index, d.values, marker="o", ms=3.5, lw=1.8, color=col, label=lab)
ax.axvspan(17.5, 20.5, color=OR, alpha=0.12)
ax.set_xlabel("layer swapped (all 28 heads, twin's activity)"); ax.set_ylabel("clicks landing on the twin target")
ax.set_title("Layer sweep: the answer is decided in layers 18-20"); ax.set_xticks(range(0, 28, 2)); ax.set_ylim(-0.02, 0.8)
style(ax); ax.legend(facecolor=BG, edgecolor=GR, labelcolor=FG, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "layer_sweep.png"), dpi=160, facecolor=BG); plt.close(fig)

R = pd.read_csv(os.path.join(ROOT, "results", "per_primitive_ci.csv"))
models = ["Qwen", "UI-TARS", "GTA1"]
def val(m, test, col):
    x = R[(R.model == m) & (R.test == test) & (R.primitive == "ALL") & (R.arm == "ALL")]
    return float(x[col].iloc[0]) if len(x) else np.nan
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), facecolor=BG)
x = np.arange(3); w = 0.36
for ax, test, title, lab in ((axs[0], "patch_in_twin(src correct)", "Patching: answer moves to the twin", "clicks on twin target"),
                             (axs[1], "ablation_A_broke(allpos)", "Ablation: answer breaks", "right answers that break")):
    a = [val(m, test, "cand_all") for m in models]; b = [val(m, test, "rand8") for m in models]
    ax.bar(x - w / 2, a, w, color=OR, label="the 8 heads"); ax.bar(x + w / 2, b, w, color=GR, label="8 random heads")
    for i, (u, v) in enumerate(zip(a, b)):
        if not np.isnan(u): ax.text(i - w / 2, u + 0.015, f"{u:.2f}", ha="center", color=FG, fontsize=8)
        if not np.isnan(v): ax.text(i + w / 2, v + 0.015, f"{v:.2f}", ha="center", color=FG, fontsize=8)
        if np.isnan(u): ax.text(i, 0.03, "in progress", ha="center", color=GR, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylim(0, 1.25); ax.set_ylabel(lab); ax.set_title(title); style(ax)
axs[0].legend(facecolor=BG, edgecolor=GR, labelcolor=FG, loc="upper right", fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "causal_summary.png"), dpi=160, facecolor=BG); plt.close(fig)
print("saved figures to", OUT)
