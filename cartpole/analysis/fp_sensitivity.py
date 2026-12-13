"""Sensitivity of the RQ2 results to held-out false positives (review issues M2 and M3).

  python analysis/fp_sensitivity.py

The pre-registered analysis (rq2.py) counts a mutant as detected on a suite if any pair of that suite
violates the MR, even when the same MR also violates on the original agent in that suite. Here, for
every MR (LLM and baseline), the suites where it violates on the original agent are masked: nothing
counts as detected there, and the MR's MDR is the mean over its remaining suites. Reads the run JSONs
in data/rq2/runs/ (no evaluation) and data/rq2/mr_classification.csv; prints the numbers cited in the
report next to the pre-registered ones.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import DATA_DIR  # noqa: E402
from rq2 import (HARD_MAX_BASELINES, MARGIN, detection_matrix, load_runs, rq2_baselines,  # noqa: E402
                 valid_candidates)
from run_mr import agent_names, suite_range  # noqa: E402


def fp_suites(rows, mrs, suites) -> dict:
    """{mr: bool array (n_suites,)}: True where the MR violates on the original agent."""
    idx = {s: j for j, s in enumerate(suites)}
    out = {mr: np.zeros(len(suites), dtype=bool) for mr in mrs}
    for r in rows:
        if r["mr"] in out and r["agent"] == "original" and r["violation_rate"] > 0:
            out[r["mr"]][idx[r["suite"]]] = True
    return out


def main():
    suites, mutants = suite_range("test"), agent_names("test")
    runs = load_runs(os.path.join(DATA_DIR, "rq2", "runs"))
    llm = valid_candidates(os.path.join(DATA_DIR, "funnel.csv"), os.path.join(DATA_DIR, "candidates"))
    base = rq2_baselines([k for k, r in runs.items() if r["kind"] == "baseline"])
    evaluated = set(llm["evaluated_as"])
    llm_keys = [k for k, r in runs.items() if r["kind"] == "llm" and not r["fatal"] and k in evaluated]
    rows = [{**row, "mr": k} for k, r in runs.items() for row in r["rows"]]
    det = detection_matrix(rows, base + llm_keys, mutants, suites)
    fp = fp_suites(rows, base + llm_keys, suites)
    masked = {k: d & ~fp[k] for k, d in det.items()}

    def mdr(k, m):
        keep = ~fp[k] if m is masked else np.ones(len(suites), dtype=bool)
        return float(m[k][:, keep].mean(axis=0).mean()) if keep.any() else 0.0

    def n_mut(m, keys):
        return int(np.logical_or.reduce([m[k] for k in keys]).any(axis=1).sum()) if keys else 0

    fp_free_llm = [k for k in llm_keys if not fp[k].any()]
    fp_free_base = [k for k in base if not fp[k].any()]
    print(f"LLM MRs with a held-out FP: {len(llm_keys) - len(fp_free_llm)} of {len(llm_keys)} distinct; "
          f"baselines with a held-out FP: {[k for k in base if fp[k].any()]}")

    print("\nMutants detected (pre-registered -> FP suites masked)")
    print(f"  all valid LLM MRs: {n_mut(det, llm_keys)} -> {n_mut(masked, llm_keys)}; "
          f"FP-free LLM MRs only: {n_mut(det, fp_free_llm)}")
    print(f"  nine baselines: {n_mut(det, base)} -> {n_mut(masked, base)}; FP-free baselines: {n_mut(det, fp_free_base)}")
    sheet = pd.read_csv(os.path.join(DATA_DIR, "rq2", "mr_classification.csv"), dtype=str)
    ev = dict(zip(llm["id"], llm["evaluated_as"]))
    group = sorted({ev[i] for i in sheet.loc[sheet["profile"] == "1", "id"]})
    print(f"  19-MR group (profile 1, {len(group)} distinct evaluations): each {n_mut(det, group[:1])} -> "
          f"{sorted({n_mut(masked, [k]) for k in group})}")
    by_model = llm.groupby("model")["evaluated_as"].apply(lambda s: sorted(set(s) & set(llm_keys)))
    for model, keys in by_model.items():
        print(f"  LLM MRs {model}: {n_mut(det, keys)} -> {n_mut(masked, keys)}")
    fp_free_set = set(n for n in mutants if any(masked[k][mutants.index(n)].any() for k in fp_free_base))
    llm_set = set(n for n in mutants if any(masked[k][mutants.index(n)].any() for k in llm_keys))
    print(f"  FP-free baselines' mutants all detected by masked LLM MRs: {fp_free_set <= llm_set}")

    nb = {n: sum(det[k][mutants.index(n)].any() for k in base) for n in mutants}
    hard = [n for n in mutants if nb[n] <= HARD_MAX_BASELINES]
    hit = lambda m: sum(any(m[k][mutants.index(n)].any() for k in llm_keys) for n in hard)  # noqa: E731
    print(f"\nHard mutants ({len(hard)}) detected by an LLM MR: {hit(det)} -> {hit(masked)}")

    med = float(np.median([mdr(k, det) for k in base]))
    med_m = float(np.median([mdr(k, masked) for k in base]))
    print(f"\nCondition (1): median baseline MDR {med:.4f} -> {med_m:.4f}; LLM MRs within {MARGIN}: "
          f"{sum(mdr(k, det) >= med - MARGIN for k in llm_keys)} -> "
          f"{sum(mdr(k, masked) >= med_m - MARGIN for k in llm_keys)} of {len(llm_keys)} distinct")
    mr5, mr5_m = mdr("MR5", det), mdr("MR5", masked)
    above = lambda m, ref: int(sum(mdr(ev[i], m) > ref for i in llm["id"] if ev[i] in llm_keys))  # noqa: E731
    print(f"LLM MRs (of {sum(ev[i] in llm_keys for i in llm['id'])}) with MDR above MR5 ({mr5:.4f} -> {mr5_m:.4f}): "
          f"{above(det, mr5)} -> {above(masked, mr5_m)}")

    llm = llm.assign(fp_free=llm["evaluated_as"].map(lambda k: k in fp_free_llm))
    t = llm.groupby(["model", "prompt"])["fp_free"].agg(["sum", "count"])
    print("\nValid candidates without a held-out FP, per configuration (of 50 generated):")
    print(t.rename(columns={"sum": "fp_free", "count": "valid"}).to_string())


if __name__ == "__main__":
    main()
