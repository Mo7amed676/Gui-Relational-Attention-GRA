# Plan and milestones

Status on 2026-11-28: measurement, attention analysis, patching and layer sweep are done for Qwen2.5-VL-7B and UI-TARS-1.5-7B;
ablation is done for Qwen2.5-VL-7B and nearly done for UI-TARS-1.5-7B; GTA1-7B is in progress.

| Milestone | Work | State |
|---|---|---|
| M0 Setup | Environment, data download, metric tests | Done |
| M1 Measure | 19 models on 994 items; failure taxonomy; size strata; error geometry; anchor collapse; twin consistency; base vs tuned; pair outcomes (scripts 05-11, 14) | Done |
| M2 Look inside | Per-layer, per-head attention for Qwen2.5-VL-7B, UI-TARS-1.5-7B, GTA1-7B, GUI-AIMA-3B (scripts 12, 13, 15) | Done |
| M3 Test causally | Activation patching (16), layer sweep (17), head ablation phases A-D (18) | Qwen done; UI-TARS patching and sweep done, ablation nearly done; GTA1 patching and ablation in progress |
| M4 Summaries | Merged summaries and per-primitive CIs (19, 20) | Done for the finished runs |

Findings are written with the arm (synthetic or real) and the primitive they hold for. Negative and partial results are reported.
