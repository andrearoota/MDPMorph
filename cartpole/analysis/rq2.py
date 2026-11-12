"""RQ2 (effectiveness) of the valid LLM MRs against the nine MDPMorph baselines.

  python analysis/rq2.py [--funnel data/funnel.csv] [--candidates data/candidates] [--workers 20]

Step 1, evaluation (resumable: one JSON per MR in <out>/runs/, existing ones are kept). Every valid
LLM MR runs with the tau the funnel trained, every baseline with its tau from data/thresholds/, on
the 10 held-out suites x (original agent + 80 held-out mutants). The baselines also run on the 30
training suites x 80 training mutants, because condition (2) picks the baseline strongest on training
mutants. LLM MRs are evaluated once per distinct code (identical code in two configurations gets the
same results).

Execution cost (`seconds`) is the time spent in the MR's own transform and score calls over the
held-out evaluation. Every MR, baselines included, runs in the same sandbox, so the process overhead
is the same for all. Episode simulation is left out: it depends on the agent, not on the MR, and is
shared through the trace cache, so timing it would only show which MR filled the cache first.
`wall_seconds` (with simulation) stays in the run JSONs. Workers run in parallel, so times are
comparable with each other, not absolute.

Step 2, analysis, writes to <out>/ (default data/rq2/):
  per_mr.csv   one row per baseline and per valid LLM candidate: MDR on the held-out suites (mean, min,
               max over suites), FP rate and FP suites on the original agent, held-out mutants detected,
               seconds (transform + score); LLM rows also carry model, prompt, tau, NAME and the candidate evaluated for it
  unions.csv   detection by sets of MRs (nine baselines, FP-free baselines, all LLM MRs, per model and
               prompt, baselines + LLM): MDR of the union per suite, and mutants detected on any suite
  mutants.csv  per held-out mutant: how many baselines and LLM MRs detect it; hard = at most two baselines
               do (the proposal's definition); complementarity is reported on them if there are >= 5
  jaccard.csv  per LLM MR: most similar other LLM MR and most similar baseline, by Jaccard similarity of
               their detected mutants (the proposal's rule: >= 0.9 is a duplicate), and the same on
               detected (mutant, suite) pairs as a stricter secondary measure
  mr_classification.csv  sheet for the manual single-step / multi-step / global classification of each
               valid LLM MR by both authors (codes already entered are kept on a rerun)
  summary.md   the tables and the two-condition negative rule

A mutant is detected on a suite if any of the suite's pairs violates the MR (as in evaluate.py).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import DATA_DIR  # noqa: E402
from evaluate import (baseline_keys, key_filename, complement_check, detected_mutants, load_thresholds,  # noqa: E402
                      mdr_table, median_baseline_mdr, rq2_baselines, violation_rates)
from mr_api import MRError, SandboxedMR  # noqa: E402
from rq1 import write_coding_sheet  # noqa: E402
from run_mr import (CONFIG, TraceCache, agent_names, baseline_mrs, load_agent, run, run_agent,  # noqa: E402
                    suite_range, worker_pool)

OUT_DIR = os.path.join(DATA_DIR, "rq2")
MARGIN = 0.1  # condition (1): an LLM MR counts as weaker if its MDR is more than this below the median
HARD_MAX_BASELINES = 2  # a held-out mutant is hard if at most this many baselines detect it (proposal)
HARD_MIN_COUNT = 5  # complementarity on hard mutants is reported only with at least this many (proposal)
DUPLICATE_JACCARD = 0.9  # an LLM MR duplicates another MR at this Jaccard of detected mutants (proposal)


# ---------------------------------------------------------------------------------------- evaluation

def valid_candidates(funnel_csv: str, cand_dir: str) -> pd.DataFrame:
    """Valid candidates, one row per unique code within a configuration (the funnel's dedup), with the
    path of their module and `evaluated_as`: the first candidate with the same code anywhere."""
    df = pd.read_csv(funnel_csv)
    df["valid"] = df["valid"].astype(str).str.lower().eq("true")
    v = df[df["valid"] & df["duplicate_of"].isna()].sort_values(["model", "prompt", "run", "sample"]).copy()
    v["path"] = [os.path.join(cand_dir, r.model, r.prompt, f"run{r.run}", f"c{r.sample}.py") for r in v.itertuples()]
    v["evaluated_as"] = v.groupby("code_hash")["id"].transform("first")
    return v.reset_index(drop=True)


def tasks(llm: pd.DataFrame) -> list[dict]:
    paths = {m.key: m.path for m in baseline_mrs()}
    base = [{"key": k, "kind": "baseline", "path": paths[k], "tau": t}
            for k, t in load_thresholds(sorted(paths)).items()]  # all nine are evaluated
    first = llm[llm["id"] == llm["evaluated_as"]]
    return base + [{"key": r.id, "kind": "llm", "path": r.path, "tau": float(r.tau)} for r in first.itertuples()]


def _warm(job):
    """Simulate and cache one agent's source episodes, so MR workers don't all do it at once. With
    `identity`, also its follow-up episodes from unchanged initial states, which MR2, MR4 and MR5 share."""
    agent, suites, identity = job
    actor, cache = load_agent(agent), TraceCache()
    run_agent([], actor, suites, cache=cache, agent_key=agent)
    if identity:
        cache.get(agent, actor, suites, "followup", CONFIG["noise_eps"], CONFIG["seed"])
    return agent


class Timed:
    """Wraps an MR and adds up the time spent in its own transform and score calls."""

    def __init__(self, mr):
        self.mr, self.key, self.seconds = mr, mr.key, 0.0

    def _timed(self, fn, *args):
        t = time.perf_counter()
        try:
            return fn(*args)
        finally:
            self.seconds += time.perf_counter() - t

    def transform_batch(self, inits, seeds):
        return self._timed(self.mr.transform_batch, inits, seeds)

    def score_batch(self, src_traces, fu_traces):
        return self._timed(self.mr.score_batch, src_traces, fu_traces)


def evaluate_mr(task: dict) -> dict:
    """Held-out detection rows for one MR (plus training-mutant detections for a baseline). An MR that
    fails on some agents has no rows for them (counted as not detected, reported as `missing`); one
    that can't be loaded at all gets `fatal`."""
    key, tau = task["key"], task["tau"]
    res = {"key": key, "kind": task["kind"], "tau": tau, "name": None, "rows": [], "errors": {}, "fatal": None}
    cache = TraceCache()
    suites, mutants = suite_range("test"), agent_names("test")
    try:
        # Baselines run in the sandbox too, so their cost includes the same process overhead as the LLM MRs
        with SandboxedMR(task["path"], key=key) as mr:
            res["name"] = mr.NAME
            timed = Timed(mr)
            t = time.time()
            scores, errors = run([timed], ["original", *mutants], suites, cache=cache)
            res["wall_seconds"] = round(time.time() - t, 1)
            res["seconds"] = round(timed.seconds, 2)
            res["rows"] = violation_rates(scores, {key: tau}, suites)
            res["errors"] = errors.get(key, {})
            if task["kind"] == "baseline":
                train_suites, train_mutants = suite_range("train"), agent_names("train")
                scores, errors = run([mr], train_mutants, train_suites, cache=cache)
                det = detected_mutants(violation_rates(scores, {key: tau}, train_suites), train_mutants)
                res["train_detected"] = sorted(det.get(key, set()))
                res["train_errors"] = errors.get(key, {})
    except MRError as e:
        res["fatal"] = str(e)[:300]
    return res


def _worker(job):
    task, path = job
    res = evaluate_mr(task)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def evaluate_all(todo: list[dict], run_dir: str, workers: int):
    os.makedirs(run_dir, exist_ok=True)
    jobs = [(t, os.path.join(run_dir, key_filename(t["key"]))) for t in todo]
    jobs = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{len(todo)} MRs, {len(jobs)} to evaluate", flush=True)
    if not jobs:
        return
    baselines = any(j[0]["kind"] == "baseline" for j in jobs)
    with worker_pool(workers) as pool:
        warm = [(a, suite_range("test"), baselines) for a in ["original", *agent_names("test")]]
        if baselines:
            warm += [(a, suite_range("train"), True) for a in agent_names("train")]
        t = time.time()
        list(pool.map(_warm, warm))
        print(f"source episodes cached in {time.time() - t:.0f}s", flush=True)
        # Longest first (baselines also run on the training mutants), so the pool ends evenly
        jobs.sort(key=lambda j: j[0]["kind"] != "baseline")
        for res in pool.map(_worker, jobs):
            status = f"FATAL {res['fatal']}" if res["fatal"] else f"{res.get('seconds')}s" + \
                (f", failed on {len(res['errors'])} agents" if res["errors"] else "")
            print(f"{res['key']}: {status}", flush=True)


def load_runs(run_dir: str) -> dict:
    out = {}
    for name in sorted(os.listdir(run_dir)):
        if name.endswith(".json"):
            with open(os.path.join(run_dir, name), encoding="utf-8") as f:
                r = json.load(f)
            out[r["key"]] = r
    return out


# ------------------------------------------------------------------------------------------ analysis

def detection_matrix(rows, mrs, mutants, suites) -> dict:
    """{mr: bool array (n_mutants, n_suites)}; a missing result counts as not detected."""
    idx_m, idx_s = {m: i for i, m in enumerate(mutants)}, {s: j for j, s in enumerate(suites)}
    out = {mr: np.zeros((len(mutants), len(suites)), dtype=bool) for mr in mrs}
    for r in rows:
        if r["mr"] in out and r["agent"] in idx_m and r["violation_rate"] > 0:
            out[r["mr"]][idx_m[r["agent"]], idx_s[r["suite"]]] = True
    return out


def union(det: dict, mrs) -> dict:
    """Detection by a set of MRs: MDR of the union per suite (mean, min, max) and mutants detected on
    at least one suite."""
    mrs = list(mrs)
    if not mrs:
        return {"n_mrs": 0, "mdr_mean": None, "mdr_min": None, "mdr_max": None, "mutants_detected": 0}
    any_mr = np.logical_or.reduce([det[m] for m in mrs])
    per_suite = any_mr.mean(axis=0)
    return {"n_mrs": len(mrs), "mdr_mean": float(per_suite.mean()), "mdr_min": float(per_suite.min()),
            "mdr_max": float(per_suite.max()), "mutants_detected": int(any_mr.any(axis=1).sum())}


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def nearest(det: dict, llm_keys, base_keys) -> pd.DataFrame:
    """Per LLM MR: the most similar other LLM MR and baseline by Jaccard similarity of detected mutants
    (detected = on any suite), and the same on detected (mutant, suite) pairs (`_pairs` columns)."""
    by_mutant = {k: d.any(axis=1) for k, d in det.items()}
    rows = []
    for k in llm_keys:
        row = {"mr": k}
        for suffix, sets in (("", by_mutant), ("_pairs", det)):
            for group, keys in (("llm", [o for o in llm_keys if o != k]), ("baseline", base_keys)):
                j, o = max(((jaccard(sets[k], sets[o]), o) for o in keys), default=(None, None))
                row[f"nearest_{group}{suffix}"], row[f"jaccard_{group}{suffix}"] = o, j
        jb = row["jaccard_baseline"]
        row["duplicates_baseline"] = jb is not None and jb >= DUPLICATE_JACCARD
        row["mutants_detected"], row["pairs_detected"] = int(by_mutant[k].sum()), int(det[k].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def classification_sheet(llm_rows: pd.DataFrame, det: dict, jac: pd.DataFrame, llm: pd.DataFrame, path: str):
    """Sheet for the manual classification of each valid LLM MR as single-step, multi-step or global
    (enter one of: single-step, multi-step, global), by both authors independently (code_A, code_B) and then resolved. Codes already
    entered are kept when the analysis is rerun. `profile` numbers the groups of MRs with identical
    held-out detections (1 = largest), so behavioural near-copies can be read together. Agreement:
    python analysis/rq1.py --agreement <this file>."""
    groups = llm_rows["evaluated_as"].map(lambda k: det[k].tobytes())
    rank = {g: i + 1 for i, g in enumerate(groups.value_counts().index)}
    code_file = dict(zip(llm["id"], llm["path"]))
    near = jac.set_index("mr")
    sheet = pd.DataFrame({
        "id": llm_rows["mr"], "model": llm_rows["model"], "prompt": llm_rows["prompt"], "name": llm_rows["name"],
        "mdr_mean": llm_rows["mdr_mean"].round(4), "profile": groups.map(rank),
        "nearest_baseline": llm_rows["evaluated_as"].map(near["nearest_baseline"]),
        "jaccard_baseline": llm_rows["evaluated_as"].map(near["jaccard_baseline"]).round(3),
        "file": llm_rows["mr"].map(lambda i: os.path.relpath(code_file[i], os.path.join(DATA_DIR, "..")).replace(os.sep, "/")),
    }).sort_values(["profile", "id"])
    write_coding_sheet(sheet, path)


def negative_rule(table: dict, train_detected: dict, test_detected: dict, mutants, llm_keys) -> dict:
    """The RQ2 answer is negative if (1) every valid LLM MR's MDR is more than MARGIN below the median
    baseline MDR and (2) no valid LLM MR detects a held-out mutant missed by all baselines but the
    strongest on training mutants; also negative if there is no valid LLM MR."""
    median, used = median_baseline_mdr(table)
    not_weaker = [k for k in llm_keys if table[k]["mdr_mean"] >= median - MARGIN]
    comp = complement_check(train_detected, test_detected, mutants, llm_keys)
    catches = {k: sorted(v) for k, v in comp["llm_catches"].items() if v}
    cond1, cond2 = not not_weaker, not catches
    return {"median_baseline_mdr": median, "baselines_used": used, "margin": MARGIN,
            "condition1_holds": cond1, "llm_not_weaker": not_weaker,
            "strongest_baseline": comp["strongest"], "missed_by_remaining": sorted(comp["missed_by_remaining"]),
            "condition2_holds": cond2, "llm_catches_missed": catches,
            "no_valid_llm_mr": not llm_keys, "negative": (not llm_keys) or (cond1 and cond2)}


def analyse(runs: dict, llm: pd.DataFrame, out: str) -> str:
    suites, mutants = suite_range("test"), agent_names("test")
    base_keys = [k for k, r in runs.items() if r["kind"] == "baseline"]
    evaluated = set(llm["evaluated_as"])
    llm_keys = [k for k, r in runs.items() if r["kind"] == "llm" and not r["fatal"] and k in evaluated]
    rows = [{**row, "mr": k} for k, r in runs.items() for row in r["rows"]]
    table = mdr_table(rows, mutants) if rows else {}
    det = detection_matrix(rows, base_keys + llm_keys, mutants, suites)
    test_detected = {k: {mutants[i] for i in np.flatnonzero(det[k].any(axis=1))} for k in det}

    def mr_row(k):
        r, t = runs[k], table.get(k, {})
        return {"kind": r["kind"], "name": r["name"], "tau": r["tau"], **{c: t.get(c) for c in
                ("mdr_mean", "mdr_min", "mdr_max", "fp_rate", "fp_suites", "missing")},
                "mutants_detected": len(test_detected.get(k, ())), "agents_failed": len(r["errors"]),
                "seconds": r.get("seconds"), "fatal": r["fatal"]}

    per_mr = [{"mr": k, "model": None, "prompt": None, "evaluated_as": k, **mr_row(k),
               "train_mutants_detected": len(runs[k].get("train_detected", []))} for k in base_keys]
    per_mr += [{"mr": c.id, "model": c.model, "prompt": c.prompt, "evaluated_as": c.evaluated_as,
                **mr_row(c.evaluated_as)} for c in llm.itertuples() if c.evaluated_as in runs]
    per_mr = pd.DataFrame(per_mr)
    per_mr.to_csv(os.path.join(out, "per_mr.csv"), index=False)

    used = rq2_baselines(base_keys)
    fp_free = [k for k in used if table.get(k, {}).get("fp_rate") == 0]
    llm_rows = per_mr[(per_mr["kind"] == "llm") & per_mr["evaluated_as"].isin(llm_keys)]
    sets = {"nine baselines (RQ2)": used, "baselines without FP on held-out suites": fp_free,
            "all valid LLM MRs": llm_keys}
    for col in ("model", "prompt"):
        for v, g in llm_rows.groupby(col):
            sets[f"LLM MRs, {col} {v}"] = sorted(set(g["evaluated_as"]))
    sets["nine baselines + all LLM MRs"] = used + llm_keys
    unions = pd.DataFrame([{"set": n, **union(det, m)} for n, m in sets.items()])
    unions.to_csv(os.path.join(out, "unions.csv"), index=False)

    per_mutant = pd.DataFrame([{
        "mutant": m, "operator": m.rsplit("_", 1)[0],
        "baselines": sum(m in test_detected[k] for k in used),
        "llm_mrs": sum(m in test_detected[k] for k in llm_keys),
        "llm_detecting": " ".join(k for k in llm_keys if m in test_detected[k])} for m in mutants])
    per_mutant["hard"] = per_mutant["baselines"] <= HARD_MAX_BASELINES
    per_mutant.to_csv(os.path.join(out, "mutants.csv"), index=False)

    jac = nearest(det, llm_keys, base_keys)
    jac.to_csv(os.path.join(out, "jaccard.csv"), index=False)
    classification_sheet(llm_rows, det, jac, llm, os.path.join(out, "mr_classification.csv"))

    train_detected = {k: set(runs[k].get("train_detected", [])) for k in base_keys}
    rule = negative_rule(table, train_detected, test_detected, mutants, llm_keys) if used else None
    with open(os.path.join(out, "negative_rule.json"), "w", encoding="utf-8") as f:
        json.dump(rule, f, indent=1)

    return summary(per_mr, unions, per_mutant, jac, rule, det, llm_keys, runs)


def summary(per_mr, unions, per_mutant, jac, rule, det, llm_keys, runs) -> str:
    cols = ["mr", "model", "prompt", "mdr_mean", "mdr_min", "mdr_max", "fp_rate", "fp_suites",
            "mutants_detected", "seconds"]
    base = per_mr[per_mr["kind"] == "baseline"]
    llm = per_mr[per_mr["kind"] == "llm"]
    fatal = {k: r["fatal"] for k, r in runs.items() if r["fatal"]}
    profiles = len({det[k].tobytes() for k in llm_keys})
    parts = [
        "# RQ2 effectiveness",
        f"{len(base)} baselines and {len(llm)} valid LLM candidates ({len(llm_keys)} distinct code), on the "
        f"held-out suites x (original + {len(per_mutant)} held-out mutants).",
        "## Per MR\n\nBaselines (`train_mutants_detected`: of 80 training mutants, used to pick the strongest)\n\n"
        + base[cols[:1] + cols[3:] + ["train_mutants_detected"]].round(4).to_markdown(index=False),
        "LLM MRs\n\n" + (llm[cols + ["evaluated_as"]].sort_values("mdr_mean", ascending=False).round(4)
                         .to_markdown(index=False) if len(llm) else "None."),
    ]
    if fatal:
        parts.append("MRs that could not be evaluated:\n\n" + "\n".join(f"- {k}: {v}" for k, v in fatal.items()))
    parts.append("## Unions\n\n" + unions.round(4).to_markdown(index=False))
    if rule:
        lines = [
            f"Median held-out MDR of the {len(rule['baselines_used'])} RQ2 baselines: **{rule['median_baseline_mdr']:.4f}**"
            f" (condition (1) needs every LLM MR below {rule['median_baseline_mdr'] - rule['margin']:.4f}).",
            f"- Condition (1) holds: **{rule['condition1_holds']}**"
            + (f"; LLM MRs not more than {rule['margin']} below: {', '.join(rule['llm_not_weaker'])}"
               if rule["llm_not_weaker"] else ""),
            f"- Strongest baseline on training mutants: {rule['strongest_baseline']}. Held-out mutants missed by the "
            f"other baselines: {', '.join(rule['missed_by_remaining']) or 'none'}.",
            f"- Condition (2) holds: **{rule['condition2_holds']}**"
            + ("".join(f"\n  - {k} detects {', '.join(v)}" for k, v in rule["llm_catches_missed"].items())),
            f"\n**RQ2 negative: {'yes' if rule['negative'] else 'no'}**"
            + (" (no valid LLM MR)" if rule["no_valid_llm_mr"] else ""),
        ]
        parts.append("## Negative rule\n\n" + "\n".join(lines))
    hard = per_mutant[per_mutant["hard"]].drop(columns=["llm_detecting", "hard"])
    by_count = ", ".join(f"{n} by {b}" for b, n in hard["baselines"].value_counts().sort_index().items())
    if len(hard) >= HARD_MIN_COUNT:
        note = (f"At least {HARD_MIN_COUNT}, so complementarity is also reported on them: "
                f"{int((hard['llm_mrs'] > 0).sum())} of {len(hard)} are detected by at least one valid LLM MR "
                f"(fewest: {int(hard['llm_mrs'].min())} LLM MRs, median {hard['llm_mrs'].median():g}).")
    else:
        note = f"Fewer than {HARD_MIN_COUNT}, so no conclusion on complementarity is drawn from them."
    parts.append(f"## Hard mutants (detected by at most {HARD_MAX_BASELINES} RQ2 baselines on the held-out suites): "
                 f"{len(hard)}" + (f" (detected {by_count} baselines)" if len(hard) else "") + f"\n\n{note}\n\n"
                 + (hard.to_markdown(index=False) if len(hard) else "None."))
    if len(jac):
        dup = jac[jac["duplicates_baseline"]]
        dup_pairs = jac[jac["jaccard_baseline_pairs"] >= DUPLICATE_JACCARD]
        dup_llm = jac[jac["jaccard_llm"] >= DUPLICATE_JACCARD]
        per_base = ", ".join(f"{n} nearest to {b}" for b, n in dup["nearest_baseline"].value_counts().items())
        parts.append(
            f"## Duplicates (Jaccard similarity >= {DUPLICATE_JACCARD} of detected mutants)\n\n"
            f"{len(llm_keys)} distinct LLM code, {profiles} distinct detection profiles. "
            f"**{len(dup)} LLM MRs duplicate a baseline**" + (f" ({per_base})" if len(dup) else "")
            + f"; {len(dup_llm)} duplicate another LLM MR. On (mutant, suite) pairs, a stricter secondary "
            f"measure, {len(dup_pairs)} duplicate a baseline"
            + (f" ({', '.join(dup_pairs['mr'])})" if len(dup_pairs) else "") + ".\n\n"
            + jac.round(4).to_markdown(index=False))
    cost = per_mr.groupby("kind")["seconds"].describe()[["count", "50%", "min", "max"]].rename(columns={"50%": "median"})
    parts.append("## Execution cost (seconds in transform + score per MR over the held-out evaluation, all in the sandbox)\n\n"
                 + cost.round(1).to_markdown())
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--funnel", default=os.path.join(DATA_DIR, "funnel.csv"))
    parser.add_argument("--candidates", default=os.path.join(DATA_DIR, "candidates"))
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    llm = valid_candidates(args.funnel, args.candidates)
    run_dir = os.path.join(args.out, "runs")
    evaluate_all(tasks(llm), run_dir, args.workers)
    text = analyse(load_runs(run_dir), llm, args.out)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
