import multiprocessing as mp
import os
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "llm"))

import funnel  # noqa: E402
from generate import extract_code  # noqa: E402

CANDIDATES = {
    "syntax": ("def transform(s0, rng) return s0\ndef score(a, b): return 0.0\n", "executes", "syntax"),
    "no_import": ("def transform(s0, rng):\n    return s0.copy()\n\ndef score(src, fu):\n"
                  "    return math.fabs(src.length - fu.length)\n", "executes", "NameError"),
    "unseeded": ("import numpy as np\n\ndef transform(s0, rng):\n    return s0 + np.random.uniform(-0.01, 0.01, 4)\n\n"
                 "def score(src, fu):\n    return float(src.actions[0] != fu.actions[0])\n", "deterministic",
                 "follow-up states differ"),
    "random_score": ("import numpy as np\n\ndef transform(s0, rng):\n    return s0.copy()\n\n"
                     "def score(src, fu):\n    return float(np.random.rand())\n", "deterministic", "scores differ"),
    "stateful": ("calls = [0]\n\ndef transform(s0, rng):\n    return s0.copy()\n\n"
                 "def score(src, fu):\n    calls[0] += 1\n    return float(calls[0])\n", "deterministic",
                 "state kept between calls"),
    "vacuous": ("NAME = 'v'\n\ndef transform(s0, rng):\n    return s0.copy()\n\ndef score(src, fu):\n    return 0.0\n",
                "detects", "no training mutant"),
    "forbidden": ("import os\n\ndef transform(s0, rng):\n    return s0\n\ndef score(a, b):\n    return 0.0\n",
                  "executes", "forbidden import"),
}

GOOD = textwrap.dedent("""
    import numpy as np

    NAME = "episode length"


    def transform(s0, rng):
        return s0.copy()


    def score(src, fu):
        return float(abs(src.length - fu.length))
""")


@pytest.fixture(autouse=True)
def few_mutants(monkeypatch):
    monkeypatch.setattr(funnel, "mutant_order", lambda: funnel.agent_names("train")[:3] + ["LAm_1"])


def _cand(tmp_path, name, code):
    p = tmp_path / f"{name}.py"
    p.write_text(code)
    return {"id": f"test_{name}", "model": "t", "prompt": "P1", "run": 0, "sample": 1, "code_hash": name,
            "duplicate_of": None, "path": str(p)}


@pytest.mark.parametrize("name", list(CANDIDATES))
def test_each_bad_candidate_fails_at_its_stage(tmp_path, name):
    code, stage, reason = CANDIDATES[name]
    res = funnel.evaluate_candidate(_cand(tmp_path, name, code))
    assert res["fail_stage"] == stage, res
    assert reason in res["fail_reason"], res


def test_episode_length_relation_reaches_detection(tmp_path):
    res = funnel.evaluate_candidate(_cand(tmp_path, "good", GOOD))
    assert res["detects"], res


def test_no_code_block_fails_extraction():
    res = funnel.evaluate_candidate({"id": "x", "model": "t", "prompt": "P1", "run": 0, "sample": 1,
                                     "code_hash": None, "duplicate_of": None, "path": None, "done_reason": "length"})
    assert res["fail_stage"] == "extracted"


def test_extract_code_skips_inline_thinking():
    reply = "<think>```python\nwrong = 1\n```</think>Here it is.\n```python\nright = 2\n```\n"
    assert extract_code(reply) == "right = 2\n"
    assert extract_code("no code at all") is None


def test_normalise_ignores_comments_and_docstrings():
    a = 'def f(x):\n    """doc"""\n    return x  # comment\n'
    b = "def f(x):\n\n    return x\n"
    assert funnel.normalise(a) == funnel.normalise(b)


@pytest.mark.parametrize("name", ["forbidden", "no_import", "vacuous"])
def test_no_sandbox_process_left_after_failure(tmp_path, name):
    code, stage, _ = CANDIDATES[name]
    res = funnel.evaluate_candidate(_cand(tmp_path, name, code))
    assert res["fail_stage"] == stage
    assert mp.active_children() == []
