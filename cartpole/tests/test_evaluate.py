import json

from evaluate import load_thresholds, train_thresholds
from mr_api import TrustedMR
from run_mr import CONFIG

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
