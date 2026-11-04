import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import evaluate  # noqa: E402
from evaluate import load_thresholds, train_thresholds  # noqa: E402
from mr_api import TrustedMR  # noqa: E402
from run_mr import CONFIG  # noqa: E402

# An LLM-style MR that declares a baseline's NAME: it must still be keyed and trained as itself
CODE = """
NAME = "MR4"


def transform(s0, rng):
    return s0.copy()


def score(src, fu):
    return float(abs(src.length - fu.length))
"""


def test_thresholds_keyed_by_key_not_name(tmp_path):
    path = tmp_path / "cand.py"
    path.write_text(CODE)
    mr = TrustedMR(str(path), key="cand/x")
    taus, errors = train_thresholds([mr], suite_ids=[0], out_dir=str(tmp_path))
    assert not errors and list(taus) == ["cand/x"]
    with open(tmp_path / "cand_x.json", encoding="utf-8") as f:
        res = json.load(f)
    assert res["lr"] == CONFIG["threshold"]["lr_llm"] != CONFIG["threshold"]["lr"]["MR4"]
    assert not (tmp_path / "MR4.json").exists()
    assert load_thresholds(["cand/x"], in_dir=str(tmp_path)) == taus


def test_write_results_keeps_path_like_keys_inside(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "RESULTS_DIR", str(tmp_path / "results"))
    rows = [{"agent": "original", "mr": "/abs/data/candidates/9B/P1/run1/c3.py", "suite": 40,
             "violation_rate": 0.0, "n": 100}]
    out = evaluate.write_results(rows, "t")
    written = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs]
    assert all(w.startswith(out) for w in written) and len(written) == 2
    assert not os.path.exists("/abs")
