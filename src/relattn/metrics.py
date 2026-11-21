"""Attention and statistics metrics used in the study (definitions follow the deck)."""
import numpy as np
from scipy.stats import binomtest, chi2, rankdata


def normalize(a):
    a = np.asarray(a, dtype=float)
    s = a.sum()
    return a / s if s > 0 else a


def attention_mass(attn, weights):
    """M_B = sum_p o(p,B) A(p) / sum_p A(p); `weights` are overlap fractions of box B."""
    return float((normalize(attn) * weights).sum())


def target_rank(attn, target_weights):
    """Rank (1 = highest) of the best-attended patch that overlaps the target box."""
    mask = np.asarray(target_weights).ravel() > 0
    if not mask.any():
        return None
    flat = np.asarray(attn, dtype=float).ravel()
    return int((flat > flat[mask].max()).sum()) + 1


def js_divergence(a, b, eps=1e-12):
    """Jensen-Shannon divergence (base 2, range 0..1) between two attention maps."""
    p = normalize(a).ravel() + eps
    q = normalize(b).ravel() + eps
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda x, y: float((x * np.log2(x / y)).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def auroc(scores, labels):
    """AUROC for separating label==1 from label==0 (ties handled by average ranks)."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mcnemar_p(b, c):
    """McNemar p-value: exact binomial if b+c < 25, else chi-square with continuity correction."""
    n = b + c
    if n == 0:
        return 1.0
    if n < 25:
        return float(binomtest(min(b, c), n, 0.5).pvalue)
    return float(chi2.sf((abs(b - c) - 1) ** 2 / n, 1))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def bootstrap_ci(x, stat=np.mean, n=2000, alpha=0.05, seed=13):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    vals = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
