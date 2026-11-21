# Plan and milestones

Status: planning. No experiments have been run.

| Milestone | Work | Done when |
|---|---|---|
| M0 Setup | Environment; download data; `make test` passes | tests green; dataset loads |
| M1 Measure | Reproduce OS-Atlas and Qwen2.5-VL numbers; evaluate all models | reproduction matches the paper; per-primitive table saved |
| M2 Look inside | Extract GUI-AIMA attention (every layer and head) | arrays saved for all items; grid mapping checked on examples |
| M3 Analyze | Per-head masses, target rank, twin divergence, AUROC | decision gate evaluated and written down |
| M4 Test causally | Cover anchor / random region / target; re-run | paired statistics with controls |
| M5 (optional) | Minimal-pair training | only if the gate passes |

Rules fixed before running: see the slide "Decision Rules" in docs/. Report negative results.
