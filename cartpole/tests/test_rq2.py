import evaluate
from evaluate import complement_check, median_baseline_mdr

BASE = ["MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5"]
MDR = [0.9, 0.9, 0.9, 0.1, 0.3, 0.4, 0.3, 0.3, 0.5]
MUTANTS = [f"M{i}" for i in range(6)]
# MR1.x "detect" almost everything (they also fire on the original agent)
TRAIN = {"MR1.1": set(MUTANTS), "MR1.2": set(MUTANTS[:5]), "MR1.3": set(MUTANTS[:4]), "MR2": {"M0"},
         "MR3.1": {"M0", "M1"}, "MR3.2": set(), "MR3.3": set(), "MR4": {"M2"}, "MR5": {"M0", "M1", "M2"}}
TEST = {"MR1.1": {"M0", "M1"}, "MR1.2": {"M2"}, "MR1.3": set(), "MR2": {"M0"}, "MR3.1": {"M1"},
        "MR5": {"M2", "M3"}, "LLM_a": {"M3", "M4"}, "LLM_b": {"M1"}}


def test_median_uses_all_nine_by_default():
    median, used = median_baseline_mdr({m: {"mdr_mean": v} for m, v in zip(BASE, MDR)})
    assert used == BASE and median == 0.4


def test_complement_with_all_nine():
    out = complement_check(TRAIN, TEST, MUTANTS, ["LLM_a", "LLM_b"])
    assert out["strongest"] == "MR1.1"
    assert out["missed_by_remaining"] == {"M4", "M5"}
    assert out["llm_catches"] == {"LLM_a": {"M4"}, "LLM_b": set()}


def test_exclusion_option(monkeypatch):
    monkeypatch.setitem(evaluate.CONFIG["rq2"], "excluded_baselines", ["MR1.1", "MR1.2", "MR1.3"])
    median, used = median_baseline_mdr({m: {"mdr_mean": v} for m, v in zip(BASE, MDR)})
    assert median == 0.3 and not any(m.startswith("MR1") for m in used)
    out = complement_check(TRAIN, TEST, MUTANTS, ["LLM_a", "LLM_b"])
    assert out["strongest"] == "MR5"
    assert out["missed_by_remaining"] == {"M2", "M3", "M4", "M5"}
    assert out["llm_catches"] == {"LLM_a": {"M3", "M4"}, "LLM_b": set()}


def test_llm_mrs_in_tables_are_not_baselines():
    table = {m: {"mdr_mean": v} for m, v in zip(BASE, MDR)} | {"9B_P1_run1_c1": {"mdr_mean": 1.0},
                                                               "9B_P1_run1_c2": {"mdr_mean": 1.0}}
    median, used = median_baseline_mdr(table)
    assert used == BASE and median == 0.4
    train = TRAIN | {"LLM_a": set(MUTANTS)}  # detects every training mutant, but is not a baseline
    out = complement_check(train, TEST, MUTANTS, ["LLM_a", "LLM_b"])
    assert out["strongest"] == "MR1.1" and "LLM_a" not in out["remaining"]


def test_rq2_union_jaccard_and_negative_rule():
    import numpy as np
    import rq2

    muts, suites = ["M0", "M1", "M2"], [40, 41]
    rows = [{"mr": mr, "agent": a, "suite": s, "violation_rate": v} for mr, a, s, v in [
        ("A", "M0", 40, 0.1), ("A", "M1", 41, 0.2), ("B", "M0", 40, 0.5), ("B", "M1", 41, 0.0),
        ("A", "original", 40, 0.3)]]  # original-agent rows are FP, never detections
    det = rq2.detection_matrix(rows, ["A", "B", "C"], muts, suites)
    assert det["A"].sum() == 2 and det["B"].sum() == 1 and det["C"].sum() == 0
    u = rq2.union(det, ["A", "B"])
    assert u["mutants_detected"] == 2 and u["mdr_mean"] == np.mean([1 / 3, 1 / 3])
    assert rq2.jaccard(det["A"], det["B"]) == 0.5 and rq2.jaccard(det["C"], det["C"]) == 1.0

    table = {m: {"mdr_mean": v} for m, v in zip(BASE, MDR)} | {"LLM_a": {"mdr_mean": 0.1}, "LLM_b": {"mdr_mean": 0.31}}
    # median 0.4: LLM_a (0.1) is more than 0.1 below, LLM_b (0.31) is not
    r = rq2.negative_rule(table, TRAIN, TEST, MUTANTS, ["LLM_a", "LLM_b"])
    assert r["llm_not_weaker"] == ["LLM_b"] and not r["condition1_holds"]
    assert r["llm_catches_missed"] == {"LLM_a": ["M4"]} and not r["condition2_holds"] and not r["negative"]
    table["LLM_b"]["mdr_mean"] = 0.29
    r = rq2.negative_rule(table, TRAIN, {k: v for k, v in TEST.items() if k != "LLM_a"}, MUTANTS, ["LLM_b"])
    assert r["condition1_holds"] and r["condition2_holds"] and r["negative"]
    assert rq2.negative_rule(table, TRAIN, TEST, MUTANTS, [])["negative"]
    # LLM_c failed on every agent: no table entry, MDR 0, so it is weaker and catches nothing
    r = rq2.negative_rule(table, TRAIN, TEST, MUTANTS, ["LLM_b", "LLM_c"])
    assert r["condition1_holds"] and r["llm_catches_missed"] == {}


def test_mdr_table_reports_missing_results():
    rows = [{"agent": a, "mr": "X", "suite": 40, "violation_rate": v} for a, v in
            (("original", 0.0), ("M0", 0.5))]  # no results for M1 (the MR raised on it)
    out = evaluate.mdr_table(rows, ["M0", "M1"])
    assert out["X"]["mdr_mean"] == 0.5 and out["X"]["missing"] == 1
