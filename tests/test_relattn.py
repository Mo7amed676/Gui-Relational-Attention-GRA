import numpy as np
from PIL import Image
from relattn.geometry import overlap_weights, effective_cells, area_fraction
from relattn.metrics import attention_mass, target_rank, js_divergence, auroc, mcnemar_p, holm, bootstrap_ci
from relattn.analysis import item_metrics
from relattn.occlusion import cover_box, random_same_size_box
from relattn.data import candidate_class, pairs


def test_overlap_single_cell():
    w = overlap_weights((100, 100, 200, 200), 400, 400, 4, 4)
    assert w.sum() == 1.0 and w[1, 1] == 1.0


def test_overlap_partial_and_effective_cells():
    w = overlap_weights((50, 0, 150, 100), 400, 400, 4, 4)
    assert np.isclose(w[0, 0], 0.5) and np.isclose(w[0, 1], 0.5)
    assert np.isclose(effective_cells((50, 0, 150, 100), 400, 400, 4, 4), 1.0)
    assert np.isclose(area_fraction((0, 0, 40, 40), 400, 400), 0.01)


def test_mass_and_rank():
    a = np.zeros((4, 4)); a[1, 1] = 1.0
    wa = overlap_weights((100, 100, 200, 200), 400, 400, 4, 4)
    wt = overlap_weights((200, 200, 300, 300), 400, 400, 4, 4)
    assert np.isclose(attention_mass(a, wa), 1.0) and np.isclose(attention_mass(a, wt), 0.0)
    assert target_rank(a, wa) == 1 and target_rank(a, wt) > 1


def test_js():
    a = np.zeros((4, 4)); a[0, 0] = 1
    b = np.zeros((4, 4)); b[3, 3] = 1
    assert js_divergence(a, a) < 1e-9 and js_divergence(a, b) > 0.99


def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5


def test_stats():
    assert mcnemar_p(5, 5) == 1.0 and mcnemar_p(20, 2) < 0.001
    adj = holm([0.01, 0.04, 0.03])
    assert np.all(adj >= [0.01, 0.04, 0.03]) and np.all(adj <= 1)
    lo, hi = bootstrap_ci(np.arange(100))
    assert lo < 49.5 < hi


def test_item_metrics_anchor_collapse_pattern():
    attn = np.zeros((2, 3, 4, 4)); attn[:, :, 1, 1] = 1.0
    m = item_metrics(attn, (100, 100, 200, 200), (200, 200, 300, 300), (300, 300, 400, 400), (400, 400))
    assert np.allclose(m["m_anchor"], 1.0) and np.allclose(m["m_target"], 0.0)
    assert np.all(m["target_rank"] > 1)


def test_occlusion():
    img = Image.new("RGB", (100, 100), (10, 20, 30))
    for x in range(40, 60):
        for y in range(40, 60):
            img.putpixel((x, y), (250, 0, 0))
    out = cover_box(img, (40, 40, 60, 60), "fill")
    assert out.getpixel((50, 50)) == (10, 20, 30) and out.getpixel((5, 5)) == (10, 20, 30)
    assert cover_box(img, (40, 40, 60, 60), "blur").size == img.size
    r = random_same_size_box((40, 40, 60, 60), (100, 100), avoid=[(40, 40, 60, 60)])
    assert r is not None and (r[2] - r[0]) == 20


def test_candidate_class_and_pairs():
    it = {"target_bbox": [0, 0, 10, 10], "distractor_bbox": [20, 20, 30, 30], "pair_id": 1, "relation_idx": 1}
    assert candidate_class(5, 5, it) == "target" and candidate_class(25, 25, it) == "distractor"
    assert candidate_class(50, 50, it) == "neither"
    assert list(pairs([it]).keys()) == [1]
