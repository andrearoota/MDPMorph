"""Threshold training and mutation-testing evaluation (MDPMorph Steps 1 and 2).

  python evaluate.py split                 # 10 train / 10 held-out mutants per operator (seeded)
  python evaluate.py thresholds            # tau for the nine baselines on the 30 training suites

The rest is the library that pilot.py and analysis/rq2.py evaluate with. A mutant is detected by
an MR on a suite if any of the suite's test pairs violates the MR (failure rate > 0, as in [1]);
MDR on a suite = detected / (total - equivalent), with equivalent = 0 because every mutant passed
the behaviour check.
"""

import argparse
import functools
import json
import os
import re

import numpy as np

from common import DATA_DIR
from run_mr import CALIBRATED_DIR, CONFIG, agent_names, baseline_mrs, load_agent, run_agent, suite_range
from threshold import train_tau

THRESHOLD_DIR = os.path.join(DATA_DIR, "thresholds")


def make_split(per_half: int = 10, seed: int = 0) -> dict:
    by_op = {}
    for name in agent_names():
        by_op.setdefault(name.rsplit("_", 1)[0], []).append(name)
    rng = np.random.default_rng(seed)
    split = {"train": [], "test": [], "seed": seed}
    for op, names in by_op.items():
        perm = rng.permutation(len(names))
        split["train"] += [names[i] for i in perm[:per_half]]
        split["test"] += [names[i] for i in perm[per_half : 2 * per_half]]
    with open(os.path.join(CALIBRATED_DIR, "split.json"), "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
    return split


def safe_filename(key: str) -> str:
    """File or folder name for an MR key (keys can be paths or ids; never create subfolders)."""
    return re.sub(r"[^\w.-]", "_", key)


def key_filename(key: str) -> str:
    return safe_filename(key) + ".json"


def train_thresholds(mrs, suite_ids=None, lr=None, out_dir=THRESHOLD_DIR) -> tuple[dict, dict]:
    """({mr.key: tau}, {mr.key: error}) from the original agent's scores on the training suites. The
    key is the unique identifier; NAME is only descriptive and may be missing or duplicated for LLM MRs."""
    suite_ids = suite_ids or suite_range("train")
    cfg = CONFIG["threshold"]
    scores, errors = run_agent(mrs, load_agent("original"), suite_ids)
    taus = {}
    os.makedirs(out_dir, exist_ok=True)
    for mr in mrs:
        if mr.key not in scores:
            continue
        s = scores[mr.key]
        if mr.FIXED_TAU is not None:
            res = {"tau": float(mr.FIXED_TAU), "fixed": True, "training_violations": int(np.sum(s > mr.FIXED_TAU))}
        else:
            rate = lr if lr is not None else cfg["lr"].get(mr.key, cfg["lr_llm"])
            res = train_tau(s, rate, cfg["lr_down_ratio"], cfg["max_epochs"], cfg["decay"], seed=CONFIG["seed"])
            res["lr"] = rate
        res["training_fp_rate"] = float(np.mean(s > res["tau"]))
        taus[mr.key] = res["tau"]
        with open(os.path.join(out_dir, key_filename(mr.key)), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return taus, errors


def load_thresholds(keys, in_dir=THRESHOLD_DIR) -> dict:
    out = {}
    for k in keys:
        with open(os.path.join(in_dir, key_filename(k)), encoding="utf-8") as f:
            out[k] = json.load(f)["tau"]
    return out


def violation_rates(scores: dict, taus: dict, suite_ids) -> list[dict]:
    """Rows (agent, mr, suite, violation_rate, n) from run() output."""
    rows = []
    for agent, by_mr in scores.items():
        for mr, s in by_mr.items():
            per_suite = np.asarray(s).reshape(len(suite_ids), -1) > taus[mr]
            for k, suite in enumerate(suite_ids):
                rows.append({"agent": agent, "mr": mr, "suite": suite,
                             "violation_rate": float(per_suite[k].mean()), "n": per_suite.shape[1]})
    return rows


def mdr_table(rows, mutants) -> dict:
    """Per MR: MDR per suite (mean / min / max) and FP rate on the original agent. A (mutant, suite)
    without results (the MR raised on that agent, see run() errors) counts as not detected and is
    reported in `missing`, so it is visible instead of crashing or vanishing."""
    by_mr = {}
    for r in rows:
        by_mr.setdefault(r["mr"], []).append(r)
    out = {}
    for mr, sub in by_mr.items():
        suites = sorted({r["suite"] for r in sub})
        det = {(r["agent"], r["suite"]): r["violation_rate"] > 0 for r in sub}
        per_suite = [np.mean([det.get((m, s), False) for m in mutants]) for s in suites]
        missing = sum((m, s) not in det for m in mutants for s in suites)
        fp = [r["violation_rate"] for r in sub if r["agent"] == "original"]
        out[mr] = {"mdr_mean": float(np.mean(per_suite)), "mdr_min": float(np.min(per_suite)),
                   "mdr_max": float(np.max(per_suite)), "fp_rate": float(np.mean(fp)) if fp else None,
                   "fp_suites": int(np.sum(np.array(fp) > 0)) if fp else None, "missing": missing}
    return out


@functools.lru_cache(maxsize=1)
def baseline_keys() -> frozenset:
    return frozenset(m.key for m in baseline_mrs())


def rq2_baselines(names) -> list[str]:
    """Baseline MRs used in both RQ2 conditions: the nine baselines among `names` (tables may also
    hold LLM MRs), minus any listed in config rq2.excluded_baselines (empty: the approved proposal
    compares against all nine)."""
    excluded = set(CONFIG["rq2"]["excluded_baselines"])
    return [mr for mr in names if mr in baseline_keys() and mr not in excluded]


def median_baseline_mdr(table: dict) -> tuple[float, list[str]]:
    """RQ2 condition (1): median held-out MDR of the RQ2 baselines."""
    used = rq2_baselines(table)
    return float(np.median([table[mr]["mdr_mean"] for mr in used])), used


def complement_check(train_detected: dict, test_detected: dict, test_mutants, llm_mrs) -> dict:
    """RQ2 condition (2). The strongest RQ2 baseline is the one detecting most training mutants
    (ties: first in name order). Returns it, the held-out mutants missed by the remaining RQ2
    baselines, and for each LLM MR the missed mutants it detects. Condition (2) holds (negative)
    iff every llm_catches set is empty."""
    baselines = sorted(rq2_baselines(train_detected))
    strongest = max(baselines, key=lambda mr: len(train_detected[mr]))
    remaining = [mr for mr in baselines if mr != strongest]
    covered = set().union(*(test_detected.get(mr, set()) for mr in remaining))
    missed = set(test_mutants) - covered
    return {
        "strongest": strongest,
        "remaining": remaining,
        "missed_by_remaining": missed,
        "llm_catches": {mr: test_detected.get(mr, set()) & missed for mr in llm_mrs},
    }


def detected_mutants(rows, mutants) -> dict:
    """Per MR: set of mutants detected on at least one suite."""
    out = {}
    for r in rows:
        if r["agent"] in mutants and r["violation_rate"] > 0:
            out.setdefault(r["mr"], set()).add(r["agent"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["split", "thresholds"])
    args = parser.parse_args()

    if args.command == "split":
        split = make_split()
        print(f"split: {len(split['train'])} train / {len(split['test'])} held-out mutants")
        return

    taus, _ = train_thresholds(baseline_mrs())
    for n, t in taus.items():
        with open(os.path.join(THRESHOLD_DIR, key_filename(n)), encoding="utf-8") as f:
            res = json.load(f)
        print(f"{n:6s} tau {t:10.4f}  training FP rate {res['training_fp_rate']:.4f}  "
              f"epochs {res.get('epochs', '-')}  converged {res.get('converged', '-')}")


if __name__ == "__main__":
    main()
