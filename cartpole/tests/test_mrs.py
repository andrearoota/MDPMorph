import os
import sys
import textwrap

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mr_api import MRError, SandboxedMR, check_source  # noqa: E402
from run_mr import BASELINE_DIR, CONFIG, baseline_mrs, load_agent, run_agent  # noqa: E402

SUITES = [0]


def test_baselines_load_and_match_config():
    mrs = {m.NAME: m._mr for m in baseline_mrs()}
    assert sorted(mrs) == ["MR1.1", "MR1.2", "MR1.3", "MR2", "MR3.1", "MR3.2", "MR3.3", "MR4", "MR5"]
    c = CONFIG["mr1_3"]
    assert mrs["MR1.1"].DELTA == mrs["MR3.1"].DELTA == c["delta"]
    assert np.array_equal(mrs["MR1.2"].GAMMA, c["gamma"]) and np.array_equal(mrs["MR3.2"].GAMMA, c["gamma"])
    assert mrs["MR1.3"].LAMBDA == mrs["MR3.3"].LAMBDA == c["lambda"]
    assert mrs["MR3.1"].K == c["k"]
    assert (mrs["MR2"].I, mrs["MR2"].J) == (CONFIG["mr2"]["i"], CONFIG["mr2"]["j"])


def test_identity_mrs_zero_without_noise_nonzero_with_noise():
    mrs = [m for m in baseline_mrs() if m.NAME in ("MR4", "MR5")]
    actor = load_agent("original")
    quiet, _ = run_agent(mrs, actor, SUITES, eps=0.0, seed=0)
    assert all(np.all(quiet[n] == 0) for n in ("MR4", "MR5"))
    noisy, _ = run_agent(mrs, actor, SUITES, eps=CONFIG["noise_eps"] or 3e-3, seed=0)
    assert np.any(noisy["MR4"] > 0)


def test_baselines_load_through_sandbox():
    for f in sorted(os.listdir(BASELINE_DIR)):
        if f.endswith(".py"):
            mr = SandboxedMR(os.path.join(BASELINE_DIR, f))
            assert mr.NAME.startswith("MR")
            mr.close()


@pytest.mark.parametrize("code,reason", [
    ("import os\ndef transform(s0, rng): return s0\ndef score(a, b): return 0.0", "forbidden import"),
    ("def transform(s0, rng): return open('x')\ndef score(a, b): return 0.0", "forbidden name"),
    ("def transform(s0, rng): return s0.__class__\ndef score(a, b): return 0.0", "forbidden attribute"),
    ("def transform(s0, rng): return s0", "missing function"),
    ("def transform(s0, rng) return s0", "syntax"),
])
def test_static_check_rejects(code, reason):
    with pytest.raises(MRError, match=reason):
        check_source(code)


def test_sandbox_reports_runtime_errors_and_timeouts(tmp_path):
    crash = tmp_path / "crash.py"
    crash.write_text(textwrap.dedent("""
        def transform(s0, rng):
            return s0
        def score(src, fu):
            return 1 / 0
    """))
    mr = SandboxedMR(str(crash))
    _, errors = run_agent([mr], load_agent("original"), SUITES, eps=0.0, seed=0)
    assert "ZeroDivisionError" in errors[mr.key]
    mr.close()

    hang = tmp_path / "hang.py"
    hang.write_text("def transform(s0, rng):\n    while True: pass\ndef score(a, b):\n    return 0.0\n")
    mr = SandboxedMR(str(hang), timeout=2, timeout_per_item=0)
    _, errors = run_agent([mr], load_agent("original"), SUITES, eps=0.0, seed=0)
    assert "timeout" in errors[mr.key]
    # The worker was killed: later calls must fail as MRError (recorded), not BrokenPipeError (crash)
    _, errors = run_agent([mr], load_agent("original"), SUITES, eps=0.0, seed=0)
    assert "not running" in errors[mr.key]


def test_call_timeout_scales_with_batch_size():
    mr = SandboxedMR(os.path.join(BASELINE_DIR, "mr5.py"), timeout=120, timeout_per_item=0.1)
    assert mr.call_timeout(100) == 130 and mr.call_timeout(3000) == 420
    mr.close()
