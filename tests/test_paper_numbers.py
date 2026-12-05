"""Rebuild every number in the main paper from results/ and check it to the precision the paper prints.

Runs on a CPU in seconds and needs no models.
"""
import numpy as np
import pytest

pytest.importorskip("yaml")

from paper.figure_data import fig2, fig3, fig4
from paper.tables import table1, table2, text_numbers


def close(value, expected, decimals):
    """True when value prints as expected at this many decimals."""
    return abs(value - expected) <= 0.5 * 10 ** -decimals + 1e-9


def check(values, expected, decimals):
    assert len(values) == len(expected)
    for v, e in zip(values, expected):
        assert close(v, e, decimals), (list(values), expected)


def test_fig2():
    n = fig2.numbers()
    check([n["means"][r] for r in ("pooled", "trained", "translatent", "ridge", "ridge_tokens", "translatent_unpaired", "vecmap", "floor")],
          [0.935, 0.924, 0.899, 0.909, 0.869, 0.865, 0.821, 0.497], 3)
    # the dots of Figure 2b: pooled states and the token-state ridge, per receiver
    check([n["pooled"][m] for m in fig2.ORDER], [0.965, 0.954, 0.939, 0.942, 0.920, 0.892], 3)
    ridge = [np.mean([v for (a, b), v in n["rows"]["ridge_tokens"].items() if b == m]) for m in fig2.ORDER]
    check(ridge, [0.914, 0.887, 0.858, 0.894, 0.912, 0.748], 3)
    # Figure 2a: each model as a source and as a receiver
    check([n["as_source"][m] for m in fig2.ORDER], [0.92, 0.90, 0.91, 0.93, 0.83, 0.92], 2)
    check([n["as_receiver"][m] for m in fig2.ORDER], [0.92, 0.92, 0.89, 0.91, 0.90, 0.84], 2)
    (source, receiver), value = n["lowest_pair"]
    assert (source, receiver) == ("gemma4-12b", "apertus-8b") and close(value, 0.750, 3)
    assert close(n["other_document"], -0.69, 2)
    assert close(n["random_source"], 0.07, 2)


def test_table1():
    n = table1.numbers()["cells"]
    rows = {"TransLatent": ([0.21, 0.65], [0.29, 0.58]),
            "Loss-trained stitch": ([0.20, 0.66], [0.23, 0.51]),
            "Token-state ridge": ([0.09, 0.41], [0.18, 0.45])}
    for row, (facts, photographs) in rows.items():
        check([n["facts"][row][m][0] for m in ("top1", "top10")], facts, 2)
        check([n["photographs"][row][m][0] for m in ("top1", "top10")], photographs, 2)


def test_table2():
    n = table2.numbers()
    expected = {"TransLatent": [99, 97, 94, 86], "TransLatent (no paired text)": [93, 88, 80, 58],
                "Matched": [23, 19, 13, 10], "Crosscoder": [26, 15, 13, 13]}
    for row, values in expected.items():
        check([n["share"][row][s][0] for s in table2.SIZES], values, 0)
    check([n["fve"][row][0] for row, _ in table2.ROWS], [0.41, 0.40, 0.36, 0.40], 2)
    assert list(n["single_run"].values()) == [(127, 128), (247, 256), (478, 507), (850, 1000)]


def test_photographs_by_pair():
    top1 = table1.photograph_scores()["full_rot"]["top1"]
    assert close(min(top1), 0.02, 2) and close(max(top1), 0.64, 2)


def test_held_out_model():
    h = text_numbers.held_out_model()
    assert close(h["agreement"], 0.948, 3) and close(h["fve_ratio"], 0.947, 3)


def test_fig3_steering():
    n = fig3.numbers()
    means = n["means"]
    check([means[k] for k in ("written", "written_tl", "prompt", "tl", "cc", "tldm", "lin", "dm", "rnd")],
          [0.826, 0.804, 0.768, 0.579, 0.453, 0.501, 0.495, 0.483, 0.071], 3)
    check([means["held_out"], means["held_out_own"]], [0.52, 0.46], 2)
    # 121% is the mean of the per-model ratios (a ratio of the means gives 120%). 97% holds either way.
    assert close(n["ratios"]["shared_over_own"]["mean_of_ratios"], 1.21, 2)
    r = n["ratios"]["written_transferred_over_own"]
    assert close(r["ratio_of_means"], 0.97, 2) and close(r["mean_of_ratios"], 0.97, 2)
    d = n["shared_minus_own"]
    assert close(d["mean"], 0.10, 2) and close(d["lo"], 0.06, 2) and close(d["hi"], 0.13, 2)


def test_fig4():
    n = fig4.numbers()
    check(n["bands"]["families"], [0.41, 0.45, 0.53, 0.59, 0.77], 2)
    check(n["bands"]["seeds"], [0.59, 0.63, 0.69, 0.71, 0.83], 2)
    check(n["bands"]["finetunes"], [0.90, 0.91, 0.92, 0.90, 0.95], 2)
    check(n["bands"]["floor"], [0.00, 0.00, 0.01, 0.04, 0.13], 2)
    for kind, medians, ranges in (("families", [0.91, 0.38, 0.06], [None, (0.32, 0.47), (0.04, 0.11)]),
                                  ("seeds", [0.88, 0.51, 0.06], [(0.84, 0.93), (0.47, 0.56), (0.03, 0.15)]),
                                  ("finetunes", [0.96, 0.97, 1.00], [(0.94, 0.98), (0.84, 0.98), (0.97, 1.00)])):
        check([row[0] for row in n["neurons"][kind]], medians, 2)
        for row, r in zip(n["neurons"][kind], ranges):
            assert r is None or (close(row[1], r[0], 2) and close(row[2], r[1], 2))
    assert close(n["neuron_chance"]["families"], 0.09, 2) and close(n["neuron_chance"]["seeds"], 0.03, 2)


def test_theme_free_frame():
    t = text_numbers.theme_free_frame()
    assert close(t["theme_free"], 0.8988, 4) and close(t["joint"], 0.8988, 4)


def test_frames():
    f = text_numbers.frames()
    check([f["token-only"][k] for k in ("token", "passage")] + [f["joint"][k] for k in ("token", "passage")]
          + [f["passage-only"][k] for k in ("token", "passage")], [0.48, 0.60, 0.52, 0.73, 0.50, 0.75], 2)
    check([f[k]["recovery"] for k in ("token-only", "joint", "passage-only")], [0.888, 0.899, 0.893], 3)


def test_unpaired_seeds():
    u = list(text_numbers.unpaired_seeds().values())
    paired = text_numbers.frames()["token-only"]["recovery"]
    assert close(min(u), 0.861, 3) and close(max(u), 0.865, 3)
    assert close(100 * (paired - max(u)), 2.3, 1) and close(100 * (paired - min(u)), 2.7, 1)


def test_round_trip():
    r = text_numbers.round_trip()
    assert close(r["variance"]["translatent"], 1.000, 3)
    check([r["variance"]["ridge"], r["variance"]["trained"]], [0.48, 0.48], 2)
    rec = r["recovery"]
    check([rec[m][k] for m in ("translatent", "ridge", "trained") for k in ("one_way", "round_trip")],
          [0.899, 0.899, 0.869, 0.759, 0.924, 0.829], 3)
    assert r["inverse_worse"] == {"ridge": 29, "trained": 26}


def test_geometry():
    g = text_numbers.geometry()
    check([g[m]["neighbors"] for m in ("ridge", "ridge_passages", "trained")], [0.61, 0.67, 0.64], 2)
    assert min(g[m]["stretch"] for m in ("ridge", "ridge_passages", "trained")) > 30
    e = text_numbers.fitted_entries()
    assert round(e["pairwise"] / 1e6) == 493 and round(e["translatent"] / 1e6) == 100


def test_attached_models():
    a = text_numbers.attached_models()
    assert len(a) == 14
    mean = lambda k, ms=a: np.mean([a[m][k] for m in ms])
    assert close(mean("as_source"), 0.907, 3) and close(mean("as_receiver"), 0.886, 3)
    assert close((mean("as_source") + mean("as_receiver")) / 2, 0.897, 3)
    assert close(mean("features"), 0.849, 3) and close(mean("features", [m for m in a if m != "smollm2-135m"]), 0.886, 3)
    pooled = [m for m in a if a[m]["pooled"] is not None]
    assert len(pooled) == 12
    assert close(np.mean([a[m]["pooled"] for m in pooled]), 0.941, 3) and close(mean("as_receiver", pooled), 0.894, 3)
