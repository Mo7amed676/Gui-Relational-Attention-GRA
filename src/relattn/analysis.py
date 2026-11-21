"""Per-item, per-head attention metrics."""
import numpy as np
from .geometry import overlap_weights
from .metrics import attention_mass, target_rank


def item_metrics(attn, anchor_box, target_box, distractor_box, img_size):
    """attn: array (L, H, grid_h, grid_w) = ANCHOR-to-patch attention for every layer and head.

    Returns a dict of (L, H) arrays: m_anchor, m_target, m_distractor, target_rank.
    Analyze heads BEFORE aggregation: the model's final prediction is already an aggregate.
    """
    L, H, gh, gw = attn.shape
    W, Hh = img_size
    wa = overlap_weights(anchor_box, W, Hh, gw, gh)
    wt = overlap_weights(target_box, W, Hh, gw, gh)
    wd = overlap_weights(distractor_box, W, Hh, gw, gh)
    out = {k: np.zeros((L, H)) for k in ("m_anchor", "m_target", "m_distractor", "target_rank")}
    for l in range(L):
        for h in range(H):
            a = attn[l, h]
            out["m_anchor"][l, h] = attention_mass(a, wa)
            out["m_target"][l, h] = attention_mass(a, wt)
            out["m_distractor"][l, h] = attention_mass(a, wd)
            r = target_rank(a, wt)
            out["target_rank"][l, h] = np.nan if r is None else r
    return out
