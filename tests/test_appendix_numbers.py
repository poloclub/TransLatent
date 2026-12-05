"""Rebuild the numbers quoted in the appendix from results/appendix/ and check them to the precision printed."""
import numpy as np
import pytest

pytest.importorskip("yaml")

from paper.common import result
from paper.tables import fact_fitted_rotation as ffr


def close(value, expected, decimals):
    return abs(value - expected) <= 0.5 * 10 ** -decimals + 1e-9


def test_reported_pairs():
    m11 = ffr.numbers()["m11"]
    m = m11["means"]
    assert close(m["rot"], 0.418, 3) and close(m["rep_rot"], 0.40, 2) and close(m["self"], 0.513, 3)
    assert {k: tuple(v) for k, v in m11["counts"].items()} == {
        "ridge": (1, 1, 5), "ridge_s": (1, 2, 4), "ridge_c": (1, 2, 4), "white": (0, 1, 6)}


def test_fitted_on_one_task_tested_on_both():
    m = ffr.numbers()["m12"]
    assert close(m["six", "swap", "doc:hub"], 0.276, 3) and close(m["six", "swap", "key:rot"], 0.221, 3)
    assert close(m["six", "swap", "self"], 0.394, 3) and close(m["six", "swap", "key:ridge_s"], 0.316, 3)
    assert close(m["six", "documents", "doc:hub"], 0.899, 3) and close(m["six", "documents", "key:rot"], 0.041, 3)
    assert close(m["reported", "documents", "key:rot"], 0.268, 3)
    assert close(m["six", "swap", "doc:ridge"], 0.114, 3) and close(m["reported", "swap", "doc:ridge_doc"], 0.078, 3)


def test_six_models():
    s = ffr.numbers()["m13"]
    z, granite = s["z"], s["granite"]
    assert s["half_depth_margin"] == (18, 3, 9) and s["best_depth_significant"] == (13, 4, 13)
    assert close(z["kr"].mean(), 0.286, 3) and close(z["fb"].mean(), 0.288, 3)
    assert close(s["token_only_at_half"], 0.202, 3) and s["joint_above_token_only"] == 30
    assert close(z["kr"][granite].mean(), 0.052, 3) and close(z["j50"][granite].mean(), 0.305, 3)
    assert close(z["fb"][granite].mean(), 0.228, 3)


def test_summary_matches_the_stored_file():
    assert ffr.summary() == result("appendix/fact_fitted_rotation/frameswap_summary.json")
