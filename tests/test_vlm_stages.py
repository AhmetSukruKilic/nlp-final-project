import numpy as np

from src.vlm_stages import CHANCE, cosine_columns, gate_verdict, reply_row, stage_rows


def _concepts(rng, n=30, d=24, signal=1.0):
    """Query and candidate sets of n concepts; row i of both shares a concept vector scaled by `signal`."""
    shared = rng.normal(size=(n, d))
    return (signal * shared + rng.normal(size=(n, d)) + 3,
            signal * shared + rng.normal(size=(n, d)) - 3)


def test_only_the_stage_that_carries_the_concept_ranks_it_first():
    rng = np.random.default_rng(0)
    q0, c0 = _concepts(rng, signal=0.0)   # S0: no concept information
    q2, c2 = _concepts(rng, signal=4.0)   # S2: strong concept information
    s0 = stage_rows(q0, c0, n_perm=200)[0]
    s2 = stage_rows(q2, c2, n_perm=200)[0]
    assert s2["top1"] > 0.9 and s2["p"] < 0.01
    assert s0["top1"] < 0.2 and s0["ci_low"] <= CHANCE * 2


def test_centered_cosine_difference_is_the_gap():
    rng = np.random.default_rng(1)
    q, c = _concepts(rng, signal=1.0)
    r = stage_rows(q, c, n_perm=100)[0]
    assert abs((r["cos_match"] - r["cos_other"]) - r["gap"]) < 1e-9
    cols = cosine_columns(q, c)
    assert cols["cos_match_raw"] != cols["cos_match"]   # the raw version is not centered


def test_layered_input_gives_one_row_per_layer():
    rng = np.random.default_rng(2)
    q, c = _concepts(rng)
    rows = stage_rows(np.stack([q, q], axis=1), np.stack([c, c], axis=1), n_perm=50)
    assert [r["layer"] for r in rows] == [0, 1]


def test_reply_row_share_and_interval():
    r = reply_row(np.array([1] * 40 + [0] * 10))
    assert r["n"] == 50 and r["top1"] == 0.8 and r["ci_low"] < 0.8 < r["ci_high"]


def _row(top1, half=0.1):
    return {"top1": top1, "ci_low": max(0.0, top1 - half), "ci_high": min(1.0, top1 + half)}


EN = {s: _row(0.9, 0.05) for s in ("S0", "S1", "S2", "S3", "S4")}


def _lang(**top1):
    base = {"S0": 0.9, "S1": 0.9, "S2": 0.9, "S3": 0.9, "S4": 0.9}
    base.update(top1)
    return {s: _row(v, 0.05) if v > 0.05 else _row(v, 0.03) for s, v in base.items()}


def test_gate_train_b_vision_stages_at_chance_and_lm_weak():
    assert gate_verdict(_lang(S0=0.02, S1=0.02, S2=0.02, S3=0.4, S4=0.4), EN) == "train-B"


def test_gate_train_a_vision_fine_lm_weak():
    assert gate_verdict(_lang(S1=0.6, S2=0.6, S3=0.4, S4=0.4), EN) == "train-A"


def test_gate_rethink_representation_fine_reply_fails():
    assert gate_verdict(_lang(S4=0.3), EN) == "rethink"


def test_gate_drop_chance_everywhere():
    assert gate_verdict(_lang(S0=0.02, S1=0.02, S2=0.02, S3=0.02, S4=0.0), EN) == "drop"


def test_gate_none_no_gap():
    assert gate_verdict(_lang(), EN) == "none"


def test_gate_uncovered_case_needs_a_person():
    # S3 and S4 like English, but S1 below it: not in ADR-QL14's table, so never an automatic run.
    assert gate_verdict(_lang(S1=0.5), EN) == "rethink"
