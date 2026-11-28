<div align="center">

# 🎯 GUI Relational Attention

### Why do GUI models fail on *"the button above Save"*, and where inside the model does the answer pass?

![status](https://img.shields.io/badge/status-experiments%20running-FF7900)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![models](https://img.shields.io/badge/models-Qwen2.5--VL%20%7C%20UI--TARS--1.5%20%7C%20GTA1-black)
![data](https://img.shields.io/badge/data-GUI--Primitives%20%C2%B7%20994%20items-informational)
![results](https://img.shields.io/badge/results-Hugging%20Face%20dataset-yellow)

[The question](#-the-question) · [Why it matters](#-why-it-matters) · [Approach](#-approach) · [Causal tests](#-the-causal-tests-explained) · [Results](#-results) · [Reproduce](#-reproduce)

</div>

---

## ❓ The question

> **Why do GUI grounding models find an element when it is *named* ("click Save") but miss it when it is *described by a relation* ("click the button above Save")? Which layers and attention heads carry that relational answer, and does GUI training change them?**

## 🧭 Why it matters

People point at interface elements by position and context, not only by name. A grounding model has to find the reference element
(the *anchor*), apply the relation, and click a *different* element (the *target*). On the GUI-Primitives benchmark
(994 items) the best of 19 models gets **31.3%** right (Claude Opus); Qwen2.5-VL-7B gets **22.0%**, and for most models **65-98% of
clicks fall outside both candidate elements**. Knowing *where* the relation is handled inside the model tells us whether the failure comes
from perception, from combining attention heads, or from the relation word, and so which fix is worth building.

Each item has a **twin**: the same screenshot, same anchor, and only the relation word changes ("above" → "below"), so the correct target changes.
A model that ignores the relation can win one twin but not both.

<details>
<summary><b>🧩 The seven primitives in GUI-Primitives (142 items each)</b></summary>

| Primitive | Relation words | Example instruction |
|---|---|---|
| `rel_pos_vertical` | above / below | "click the button above Save" |
| `rel_pos_horizontal` | to the left of / to the right of | "click the icon to the left of Search" |
| `list_ordinal` | first / second | "click the first item in the list" |
| `proximity` | nearest to / farthest from | "click the element nearest to Save" |
| `alignment` | in the same row / column as | "click the element in the same row as Save" |
| `containment` | inside / outside | "click the element inside the panel" |
| `occlusion` | fully visible / partly hidden | "click the partly hidden button" |

704 items are synthetic (rendered interfaces); 290 are real desktop screenshots from UI-Vision. The two arms are always reported separately.
</details>

## 🔬 Approach

```mermaid
flowchart LR
    A["📏 1. Measure<br/>what do models do?<br/>19 models, 994 items"] --> B["🔍 2. Look inside<br/>which heads differ between<br/>success and failure?"] --> C["🧪 3. Test causally<br/>change the heads,<br/>watch the click"]
    style A fill:#1a1a1a,stroke:#FF7900,color:#fff
    style B fill:#1a1a1a,stroke:#FF7900,color:#fff
    style C fill:#1a1a1a,stroke:#FF7900,color:#fff
```

| Stage | Scripts | What it does |
|---|---|---|
| 📏 **Measure** | `05`-`11`, `14` | Failure taxonomy, size strata, error geometry, anchor collapse, twin consistency, base vs GUI-tuned comparison, pair outcomes |
| 🔍 **Look inside** | `12`, `13`, `15` | Per-layer, per-head attention for Qwen2.5-VL-7B, UI-TARS-1.5-7B and GTA1-7B; heads ranked by how differently they treat the two twins |
| 🧪 **Test causally** | `16`-`21` | Activation patching, layer sweep, head ablation, mean-ablation control |
| 📋 **Summaries** | `19`, `20`, `make_figures.py` | Merge result files, per-primitive tables with CIs, README figures |

The three models share the Qwen2.5-VL architecture (28 layers × 28 heads), so heads can be compared one to one: **Qwen2.5-VL-7B** is the base model,
**UI-TARS-1.5-7B** and **GTA1-7B** are GUI-tuned from it.

## 🧪 The causal tests, explained

The attention analysis (stage 2) nominated **8 heads**: layer 19 heads 15, 17, 22, 23; layer 20 heads 21, 23, 27; layer 21 head 5. Stage 3 asks whether they really carry the answer.

| Test | What we do | What it tells us |
|---|---|---|
| **Patching** (`16`) | Run twin B's prompt, record the heads' output, put it into twin A's run and see whether A's click jumps to B's target | **Sufficiency**: are these heads enough to carry the answer? |
| ↳ *prefill* mode | Patch only the last prompt position | Control: the answer is not decided there (no effect) |
| ↳ *steps* mode | Patch the same heads at every generated token | The answer is written while the click coordinates are generated (strong effect) |
| **Layer sweep** (`17`) | Swap *all* heads of one layer at a time, and 4-layer windows | **Where** in depth the answer is decided |
| **Ablation** (`18`) | Zero the heads and see whether the click survives | **Necessity**: is the answer lost without them? |
| ↳ **Phase A** | Items the model got *right*: the 8 heads, each head alone, 6 random sets of 8, layers 19-21 | Does the right answer break? |
| ↳ **Phase B** | Items the model got *wrong*: the 8 heads vs random | Does the wrong click move? |
| ↳ **Phase C** | Right items: all heads of *one layer* zeroed (last position), layers 0-27 | Which layers are necessary? |
| ↳ **Phase D** | Same as C but zeroed at *every position*, prompt included | Layers whose heads act on the instruction tokens |
| **Mean-ablation** (`21`) | Replace the heads by their average output instead of zero | Control: the break is not only an effect of the unusual value zero |

Every comparison uses **8 random heads with the same layer mix** as control. Patching and ablation A/C/D only use items the model answered correctly (so "moved away" is meaningful).

## 📊 Results

*(2026-11-28; the GTA1-7B sweep and ablation are not finished yet.)*

**Where is the answer decided?** Swapping the heads of one layer moves the click to the twin's target only for layers 18, 19 and 20, in both models with a finished sweep.

![layer sweep](docs/figures/layer_sweep.png)

**Are the 8 heads sufficient and necessary?** Patching moves the click to the twin's target for 83-96% of items (twin's own click correct); 8 random heads: about 0.
Zeroing the 8 heads breaks 90-92% of right answers; 8 random heads: 4-6%.

![causal summary](docs/figures/causal_summary.png)

| Model | Patching: click lands on twin target | Ablation: right answers that break (all positions) |
|---|---|---|
| Qwen2.5-VL-7B | **0.944** [0.908, 0.979] vs 0.000 random | **0.916** [0.879, 0.953] vs 0.044 random |
| UI-TARS-1.5-7B | **0.825** [0.743, 0.900] vs 0.004 random | **0.903** [0.859, 0.942] vs 0.062 random |
| GTA1-7B | **0.955** [0.909, 0.992] vs 0.000 random | in progress |

**Where the effect holds.** It is established on the synthetic arm and is strongest for `list_ordinal` (patching 0.92-1.00 in all three models);
for `rel_pos` it is weaker (0.5-0.9 in patching). The real arm has only 9 (Qwen), 17 (UI-TARS) and 15 (GTA1) items answered correctly, so patching
cannot be tested there at scale. The full per-primitive tables for both arms are in `results/per_primitive_ci.csv`.

<details>
<summary><b>📏 What stage 1 (Measure) found</b></summary>

- **Accuracy is low and depends on the primitive.** Our runs on 982 items: Qwen2.5-VL-7B 0.216, UI-TARS-1.5-7B 0.222, GTA1-7B 0.241, GUI-AIMA-3B 0.274.
  `list_ordinal` is 81-84%; `alignment`, `containment`, `occlusion` are below 10%.
- **GUI tuning helps a little.** Versus Qwen2.5-VL-7B: GUI-AIMA-3B +5.8 points [3.0, 8.4], GTA1-7B +2.5 [0.9, 4.2], UI-TARS-1.5-7B +0.6 [-0.9, 2.2].
- **Size and source matter.** Qwen2.5-VL-7B: 0-3.5% for targets under 28 px, 34% above 48 px; at 28-48 px, 22.5% on synthetic versus 1.3% on real screenshots.
- **The model does not swap the two candidates.** In pair outcomes `swapped` is 0 for every model; most failures are clicks outside both candidates.
- **Anchor collapse is a minority pattern.** Clicks on the anchor itself: 24% of failures for Claude Opus, 6% for Qwen2.5-VL-7B, at most 2% for most others.
</details>

## 🗂️ Repository layout

```
scripts/   05-11, 14   behaviour analyses (stage 1)        12, 13, 15   attention extraction and analysis (stage 2)
           16-18, 21   patching, layer sweep, ablation, mean-ablation (stage 3)
           19, 20      merge + summarise results, per-primitive CIs        make_figures.py   README figures
src/relattn  metrics and image-intervention code (unit-tested)             tests/   unit tests
results/   small CSV/JSON tables      docs/   plan and figures      external/   pinned upstream projects (submodules)
```

## ▶️ Reproduce

<details>
<summary><b>Setup and the CPU summaries</b></summary>

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
make test            # unit tests for the metrics (no GPU, no data needed)
make data            # downloads GUI-Primitives (screenshots included) into data/

python scripts/19_summarise_results.py      # downloads the small result files from the private HF dataset, prints all summaries
python scripts/20_per_primitive_ci.py       # per-primitive results with 95% CIs, synthetic vs real arm
python scripts/make_figures.py              # redraws the figures above
```
`19` asks for a Hugging Face token (or reads `HF_TOKEN`); nothing is stored. Patching, sweep and ablation (`16`-`18`, `21`) need two T4 GPUs and write
resumable `*.jsonl` files (one marker per finished pair or item) that were uploaded to the dataset.
</details>

**What is not committed.** `data/`, `runs/`, attention arrays, model weights, tokens and API keys are git-ignored. GitHub rejects any single file over 100 MB,
so large artifacts (the data archive, attention archives, raw result rows) live in a private Hugging Face dataset.

**Reproducibility rules.** Fixed seeds, greedy decoding, real and synthetic arms reported separately, resumable runs.

## 📝 How to cite

```bibtex
@misc{mahmoud2026relattn,
  author = {Mahmoud, Mohamed},
  title  = {GUI Relational Attention: where the relational answer passes in GUI grounding models},
  year   = {2026},
  url    = {https://github.com/Mo7amed676/Gui-Relational-Attention-GRA}
}
```

## 📚 References

[1] GUI-Primitives, arXiv 2608.21832 · [2] GUI-Perturbed, arXiv 2604.14262 · [3] GUI-AIMA, arXiv 2511.00810 · [6] GTA1, arXiv 2507.05791 ·
[7] UI-TARS, arXiv 2501.12326 · [11] Few attention heads for visual grounding, arXiv 2503.06287 · [14] UI-Vision, arXiv 2503.15661

Upstream: [GUI-Primitives](https://github.com/Abrar2652/gui-primitives) (MIT; data CC BY 4.0) · [GUI-AIMA](https://github.com/sjz5202/GUI-AIMA) (Apache-2.0).
Slides: `docs/GUI_Grounding_Relational_Failures_Orange_clean.pptx` · Plan: `docs/PLAN.md`.
