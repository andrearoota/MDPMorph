import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "llm"))

from generate import write_sample  # noqa: E402
from pilot import write_noise_eps  # noqa: E402
from run_mr import TraceCache, fingerprint, load_agent  # noqa: E402


def test_trace_cache_keyed_by_weights(tmp_path):
    actor = load_agent("original")
    before = fingerprint(actor)
    cache = TraceCache(str(tmp_path))
    cache.get("original", actor, [0], "source", 0.0, 0)
    with torch.no_grad():
        actor.act_net.model[2].weight[0, 0] += 1.0  # same name, different weights
    assert fingerprint(actor) != before
    cache.get("original", actor, [0], "source", 0.0, 0)
    agent_dirs = os.listdir(tmp_path / "eps0_seed0")
    assert len(agent_dirs) == 2 and all(d.startswith("original_") for d in agent_dirs)


@pytest.mark.parametrize("line", ["noise_eps: null         # set by pilot.py\n", "noise_eps: 0.001\n"])
def test_write_noise_eps(tmp_path, line):
    p = tmp_path / "config.yaml"
    p.write_text("seed: 0\n" + line + "llm:\n  noise_eps: keep\n")
    write_noise_eps(str(p), 0.003)
    text = p.read_text()
    assert "noise_eps: 0.003" in text and "  noise_eps: keep" in text
    assert ("# set by pilot.py" in text) == ("#" in line)


def test_write_noise_eps_without_line_raises(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("seed: 0\n")
    with pytest.raises(RuntimeError, match="noise_eps"):
        write_noise_eps(str(p), 0.003)


def test_write_sample_removes_stale_code(tmp_path):
    (tmp_path / "c1.py").write_text("old = 1\n")  # left by an interrupted earlier attempt
    write_sample(str(tmp_path), 1, None, {"code_extracted": False})
    assert not (tmp_path / "c1.py").exists()
    assert json.loads((tmp_path / "c1.json").read_text())["code_extracted"] is False
    write_sample(str(tmp_path), 2, "new = 2\n", {"code_extracted": True})
    assert (tmp_path / "c2.py").read_text() == "new = 2\n"
