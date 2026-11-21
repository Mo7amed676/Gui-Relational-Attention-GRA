"""STEP 2 (Look inside): extract GUI-AIMA ANCHOR-to-patch attention.   STATUS: not implemented.

Requirements (from the GUI-AIMA paper/code, to be checked against the pinned commit):
  * eager attention for the ANCHOR rows (flash kernels do not return attention weights);
    GUI-AIMA's own code mixes FlashAttention and eager to save memory;
  * save per item an array (layers, heads, grid_h, grid_w) in float16 under runs/ (not in git);
  * record the processor grid used, so patch indices map back to pixels (see relattn.geometry).
"""
raise NotImplementedError("see docs/PLAN.md, milestone M2")
