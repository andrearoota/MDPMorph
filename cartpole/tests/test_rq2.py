import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluate import complement_check, median_baseline_mdr  # noqa: E402

BASE = ["MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5"]


def test_median_excludes_mr1():
    table = {m: {"mdr_mean": v} for m, v in zip(BASE, [0.9, 0.9, 0.9, 0.1, 0.3, 0.4, 0.3, 0.3, 0.5])}
    median, used = median_baseline_mdr(table)
    assert median == 0.3 and not any(m.startswith("MR1") for m in used)


def test_complement_ignores_mr1_and_finds_llm_only_catches():
    mutants = [f"M{i}" for i in range(6)]
    # MR1.x "detect" everything (they fire on the original agent) but must not count
    train = {m: set(mutants) for m in BASE[:3]} | {"MR2": {"M0"}, "MR3.1": {"M0", "M1"}, "MR3.2": set(),
                                                    "MR3.3": set(), "MR4": {"M2"}, "MR5": {"M0", "M1", "M2"}}
    test = {m: set(mutants) for m in BASE[:3]} | {"MR2": {"M0"}, "MR3.1": {"M1"}, "MR5": {"M2", "M3"},
                                                   "LLM_a": {"M3", "M4"}, "LLM_b": {"M1"}}
    out = complement_check(train, test, mutants, ["LLM_a", "LLM_b"])
    assert out["strongest"] == "MR5"
    assert out["missed_by_remaining"] == {"M2", "M3", "M4", "M5"}
    assert out["llm_catches"] == {"LLM_a": {"M3", "M4"}, "LLM_b": set()}
