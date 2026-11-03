"""Execute metamorphic test pairs: MRs x one agent x test suites -> violation scores.

For each test case (suite s, case c) the source run starts from the suite's initial state and
the follow-up from mr.transform(s0, rng). Seeds are derived from (seed, s, c) only, so every
agent sees the same follow-up states and the same noise streams (source and follow-up streams
differ). Work is agent-major: one agent's source episodes are simulated once and shared by all
MRs, and follow-up episodes are shared by MRs whose transforms give identical states
(e.g. MR2, MR4 and MR5 all use the identity).
"""

import csv
import glob
import hashlib
import json
import os

import numpy as np
import yaml

from common import AGENT_DIR, MUTANT_DIR, REPO_ROOT, SUITE_DIR, load_actor, load_mutant, read_suite
from mr_api import MRError, TrustedMR
from vec_env import noise_seed, simulate

CONFIG = yaml.safe_load(open(os.path.join(REPO_ROOT, "cartpole", "config.yaml"), encoding="utf-8"))
BASELINE_DIR = os.path.join(REPO_ROOT, "cartpole", "baseline_mrs")
CALIBRATED_DIR = MUTANT_DIR + "_calibrated"


def suite_range(name: str) -> list[int]:
    lo, hi = CONFIG["suites"][name]
    return list(range(lo, hi))


def baseline_mrs() -> list[TrustedMR]:
    return [TrustedMR(p) for p in sorted(glob.glob(os.path.join(BASELINE_DIR, "mr*.py")))]


def agent_names(split: str | None = None) -> list[str]:
    """'original' plus the calibrated mutants, optionally only those of one split (train/test)."""
    with open(os.path.join(CALIBRATED_DIR, "manifest.csv"), encoding="utf-8") as f:
        names = [f"{r['operator']}_{r['index']}" for r in csv.DictReader(f)]
    if split is not None:
        with open(os.path.join(CALIBRATED_DIR, "split.json"), encoding="utf-8") as f:
            names = json.load(f)[split]
    return names


def load_agent(name: str):
    if name == "original":
        return load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
    op, idx = name.rsplit("_", 1)
    return load_mutant(os.path.join(CALIBRATED_DIR, op, f"mutant_{op}_{idx}.pht"))


def case_keys(suite_ids):
    return [(s, c) for s in suite_ids for c in range(len(read_suite(s)))]


class FollowupCache:
    """Follow-up initial states per MR: they don't depend on the agent, so compute once."""

    def __init__(self, seed: int):
        self.seed = seed
        self._cache = {}

    def get(self, mr, suite_ids) -> np.ndarray:
        key = (mr.NAME, tuple(suite_ids))
        if key not in self._cache:
            inits = np.concatenate([read_suite(s) for s in suite_ids])
            seeds = [np.random.SeedSequence([self.seed, s, c, 2]) for s, c in case_keys(suite_ids)]
            self._cache[key] = mr.transform_batch(inits, seeds)
        return self._cache[key]


def run_agent(mrs, actor, suite_ids, eps=None, seed=None, followups: FollowupCache | None = None):
    """Scores of each MR on one agent. Returns ({mr_name: scores (n_cases,)}, {mr_name: error})."""
    eps = CONFIG["noise_eps"] if eps is None else eps
    seed = CONFIG["seed"] if seed is None else seed
    followups = followups or FollowupCache(seed)
    keys = case_keys(suite_ids)
    inits = np.concatenate([read_suite(s) for s in suite_ids])

    src = simulate(actor, inits, eps, [noise_seed(seed, s, c, "source") for s, c in keys])
    src_traces = [src.trace(i) for i in range(len(src))]
    fu_seeds = [noise_seed(seed, s, c, "followup") for s, c in keys]

    fu_by_inits = {}
    scores, errors = {}, {}
    for mr in mrs:
        try:
            fu_inits = followups.get(mr, suite_ids)
            h = hashlib.sha1(np.ascontiguousarray(fu_inits).tobytes()).hexdigest()
            if h not in fu_by_inits:
                fu = simulate(actor, fu_inits, eps, fu_seeds)
                fu_by_inits[h] = [fu.trace(i) for i in range(len(fu))]
            scores[mr.NAME] = mr.score_batch(src_traces, fu_by_inits[h])
        except MRError as e:
            errors[mr.NAME] = str(e)
    return scores, errors


def run(mrs, agents, suite_ids, **kwargs):
    """{agent: {mr: scores}} for many agents, sharing the follow-up states across agents."""
    followups = FollowupCache(kwargs.get("seed", CONFIG["seed"]))
    out, errors = {}, {}
    for name in agents:
        out[name], err = run_agent(mrs, load_agent(name), suite_ids, followups=followups, **kwargs)
        for mr, e in err.items():
            errors.setdefault(mr, e)
    return out, errors
