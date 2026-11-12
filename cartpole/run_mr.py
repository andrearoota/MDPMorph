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
import functools
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import yaml

from common import AGENT_DIR, CALIBRATED_DIR, REPO_ROOT, load_actor, load_mutant, read_suite
from mr_api import MRError, TrustedMR
from vec_env import Batch, noise_seed, simulate

CONFIG = yaml.safe_load(open(os.path.join(REPO_ROOT, "cartpole", "config.yaml"), encoding="utf-8"))
BASELINE_DIR = os.path.join(REPO_ROOT, "cartpole", "baseline_mrs")


def _one_torch_thread():
    torch.set_num_threads(1)


def worker_pool(workers: int) -> ProcessPoolExecutor:
    """Pool of spawned workers with one torch thread each (parallelism comes from the pool).
    ProcessPoolExecutor, not mp.Pool: Pool workers are daemonic and can't start the sandbox process."""
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_one_torch_thread)


def suite_range(name: str) -> list[int]:
    lo, hi = CONFIG["suites"][name]
    return list(range(lo, hi))


def baseline_mrs() -> list[TrustedMR]:
    return [TrustedMR(p) for p in sorted(glob.glob(os.path.join(BASELINE_DIR, "mr*.py")))]


def agent_names(split: str | None = None) -> list[str]:
    """'original' plus the calibrated mutants, optionally only those of one split (train/test)."""
    if split is not None:
        with open(os.path.join(CALIBRATED_DIR, "split.json"), encoding="utf-8") as f:
            return json.load(f)[split]
    with open(os.path.join(CALIBRATED_DIR, "manifest.csv"), encoding="utf-8") as f:
        return [f"{r['operator']}_{r['index']}" for r in csv.DictReader(f)]


def load_agent(name: str):
    if name == "original":
        return load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
    op, idx = name.rsplit("_", 1)
    return load_mutant(os.path.join(CALIBRATED_DIR, op, f"mutant_{op}_{idx}.pht"))


def case_keys(suite_ids):
    return [(s, c) for s in suite_ids for c in range(len(read_suite(s)))]


def fingerprint(actor) -> str:
    """Short hash of an agent's weights and buffers (for a MutantActor: base weights, the ReLU mask
    and the inserted layer), so cached episodes are never reused for different weights."""
    h = hashlib.sha1()
    for name, t in sorted(actor.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:12]


@functools.lru_cache(maxsize=None)
def suite_fingerprint(suite: int) -> str:
    return hashlib.sha1(np.ascontiguousarray(read_suite(suite)).tobytes()).hexdigest()[:8]


class TraceCache:
    """On-disk cache of episodes that every MR shares: an agent's source episodes and its
    identity-transform follow-ups, per suite. Entries are keyed by the agent's weights and the
    suite's initial states as well as their names, so regenerated mutants, a retrained agent or
    regenerated suites never reuse stale episodes. Written atomically, so parallel workers can
    share it."""

    def __init__(self, root: str = os.path.join(REPO_ROOT, "cartpole", "data", "trace_cache")):
        self.root = root

    def _path(self, agent_dir, role, suite, eps, seed):
        return os.path.join(self.root, f"eps{eps:g}_seed{seed}", agent_dir,
                            f"{role}_T{suite}_{suite_fingerprint(suite)}.npz")

    def get(self, agent_key, actor, suite_ids, role, eps, seed) -> list:
        agent_dir = f"{agent_key}_{fingerprint(actor)}"
        batches, missing = {}, []
        for s in suite_ids:
            p = self._path(agent_dir, role, s, eps, seed)
            try:
                with np.load(p) as d:  # indexing reads each array into memory, so they outlive the file
                    batches[s] = Batch(d["states"], d["actions"], d["lengths"])
            # PermissionError: on Windows another worker is replacing it; entries are deterministic
            except (FileNotFoundError, PermissionError):
                missing.append(s)
        if missing:
            keys = case_keys(missing)
            inits = np.concatenate([read_suite(s) for s in missing])
            b = simulate(actor, inits, eps, [noise_seed(seed, s, c, role) for s, c in keys])
            start = 0
            for s in missing:
                n = len(read_suite(s))
                part = Batch(b.states[start : start + n], b.actions[start : start + n], b.lengths[start : start + n])
                start += n
                batches[s] = part
                p = self._path(agent_dir, role, s, eps, seed)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                tmp = f"{p}.{os.getpid()}.tmp.npz"
                np.savez(tmp, states=part.states, actions=part.actions, lengths=part.lengths)
                try:
                    os.replace(tmp, p)
                except PermissionError:
                    # Windows refuses to replace a file another worker has open. The entry is
                    # deterministic, so the copy already there (or about to be) is identical.
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
        return [batches[s].trace(i) for s in suite_ids for i in range(len(batches[s]))]


class FollowupCache:
    """Follow-up initial states per MR: they don't depend on the agent, so compute once."""

    def __init__(self, seed: int):
        self.seed = seed
        self._cache = {}

    def get(self, mr, suite_ids) -> np.ndarray:
        key = (mr.key, tuple(suite_ids))
        if key not in self._cache:
            inits = np.concatenate([read_suite(s) for s in suite_ids])
            seeds = [np.random.SeedSequence([self.seed, s, c, 2]) for s, c in case_keys(suite_ids)]
            self._cache[key] = mr.transform_batch(inits, seeds)
        return self._cache[key]


def run_agent(mrs, actor, suite_ids, eps=None, seed=None, followups: FollowupCache | None = None,
              cache: TraceCache | None = None, agent_key: str | None = None):
    """Scores of each MR on one agent. Returns ({mr.key: scores (n_cases,)}, {mr.key: error}).
    With a cache and agent_key, source and identity-transform episodes come from the trace cache."""
    eps = CONFIG["noise_eps"] if eps is None else eps
    seed = CONFIG["seed"] if seed is None else seed
    followups = followups or FollowupCache(seed)
    keys = case_keys(suite_ids)
    inits = np.concatenate([read_suite(s) for s in suite_ids])
    cached = cache is not None and agent_key is not None

    if cached:
        src_traces = cache.get(agent_key, actor, suite_ids, "source", eps, seed)
    else:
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
                if cached and np.array_equal(fu_inits, inits):
                    fu_by_inits[h] = cache.get(agent_key, actor, suite_ids, "followup", eps, seed)
                else:
                    fu = simulate(actor, fu_inits, eps, fu_seeds)
                    fu_by_inits[h] = [fu.trace(i) for i in range(len(fu))]
            scores[mr.key] = mr.score_batch(src_traces, fu_by_inits[h])
        except MRError as e:
            errors[mr.key] = str(e)
    return scores, errors


def run(mrs, agents, suite_ids, cache: TraceCache | None = None):
    """({agent: {mr: scores}}, {mr: {agent: error}}) for many agents, sharing the follow-up states
    across agents. An MR that fails on an agent has no scores for it; every failure is returned."""
    followups = FollowupCache(CONFIG["seed"])
    out, errors = {}, {}
    for name in agents:
        out[name], err = run_agent(mrs, load_agent(name), suite_ids, followups=followups,
                                   cache=cache, agent_key=name)
        for mr, e in err.items():
            errors.setdefault(mr, {})[name] = e
    return out, errors
