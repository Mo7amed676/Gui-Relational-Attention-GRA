"""STEP 1 (Measure): evaluate the models on GUI-Primitives.   STATUS: not implemented.

Plan: do not re-implement the harness. Use the authors' scripts (external/gui-primitives:
scripts/02_run_diagnostic.py with one YAML per model under configs/models/), keep their
metrics, and copy only the per-item prediction files into runs/ (ignored by git).
Reproduction check first: OS-Atlas-Base-7B and Qwen2.5-VL-7B should match the numbers the
paper reports on the full benchmark before any other result is trusted.
"""
raise NotImplementedError("see docs/PLAN.md, milestone M1")
