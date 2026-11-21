# gui-relational-attention

**Question.** Why do GUI grounding models find an element when it is named ("Save") but miss it
when it is described by a relation ("the button above Save")?

**Approach (three steps).** Measure (evaluate models on GUI-Primitives) -> Look inside (read
GUI-AIMA's attention per layer and head) -> Test causally (cover the anchor, with controls).
Slides: `docs/GUI_Grounding_Relational_Failures_Orange_clean.pptx`. Plan: `docs/PLAN.md`.

**Status: planning. No experiments have been run yet.** What exists: tested metric and
image-intervention code (`src/relattn`), a data download script, and a milestone plan.
Scripts 01-04 are placeholders and say so.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
make test            # unit tests for the metrics (no GPU, no data needed)
make data            # downloads GUI-Primitives (screenshots included) into data/
python scripts/inspect_item.py 5   # saves 5 example items with boxes drawn to runs/inspect/
```

## What is not committed
`data/`, `runs/`, attention arrays, model weights and API keys are git-ignored. GitHub rejects
files over 100 MB, so large artefacts go to a Hugging Face dataset or a GitHub Release and are
linked from here. Commit small result tables (CSV/JSON) and figures.

## Upstream projects (add as pinned submodules under `external/`, do not copy code)
- GUI-Primitives: https://github.com/Abrar2652/gui-primitives (MIT; data CC BY 4.0, screenshots from UI-Vision under MIT)
- GUI-AIMA: https://github.com/sjz5202/GUI-AIMA (Apache-2.0)

## Reproducibility rules
Fixed seeds (13), greedy decoding, one `manifest.json` per run with config and git commit,
real and synthetic arms reported separately.
