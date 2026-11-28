#!/usr/bin/env python3
"""Step 15: mean-ablation control (phase M of 18_ablation.py).

Zeroing a head's output can push the model outside the activations it has ever seen. Here the heads are replaced by their
MEAN output (per decoding step, averaged over 120 random items) instead of zero.  Configs (last position, items the model
got right): cand_all_mean (the 8 heads), rand8_{0,1,2}_mean (random control), comp_zero / comp_mean (all other heads of
layers 19-21), layers_all_mean (all heads of layers 19-21).

Needs two T4 GPUs (same as 18).  Usage, e.g. on Kaggle after patching has finished:
    python scripts/21_mean_ablation.py --tag qwen2_5_vl_7b --hf_id Qwen/Qwen2.5-VL-7B-Instruct \
        --items <items.jsonl> --select_from <patch_rows.jsonl>
Output: runs/ablation_M/ablation_rows.jsonl (resumable).  Summary: python scripts/18_ablation.py --summarise_only <file>
"""
import importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("ac18", os.path.join(HERE, "18_ablation.py"))
ac = importlib.util.module_from_spec(spec)
sys.modules["ac18"] = ac
spec.loader.exec_module(ac)

if __name__ == "__main__":
    rest = sys.argv[1:]
    if "--out" not in rest:
        rest += ["--out", os.path.join(ROOT, "runs", "ablation_M")]
    sys.argv = ["18_ablation.py", "--phases", "M"] + rest
    ac.main()
