"""Validity funnel for candidate MRs (proposal Figure 1, plan B4).

  python llm/funnel.py [--candidates data/candidates] [--workers 4]

Candidates are first deduplicated per configuration (model x prompt): code that is identical
after normalisation (AST round-trip without docstrings and comments) is evaluated once, and later
copies are marked duplicate_of. Each unique candidate then goes through the stages in order and
stops at the first failure:

  0 extracted      the reply contained a Python code block
  1 executes       static check, loads in the sandbox, transform/score run on suite T0 (100 pairs)
  2 deterministic  a second, fresh sandbox run on T0 gives identical follow-up states (transform)
                   and identical scores, and so does repeating the run in the first sandbox (no state
                   kept between calls)
  3 threshold      SGD threshold training on the 30 training suites (FP = 0 on training)
  4 detects        detects >= 1 of the 80 training mutants on the training suites
  5 no_val_fp      no violation on the 10 validation suites (original agent)

Stage 4 checks the mutants in decreasing order of how many actions they change (easiest first)
and the suites in chunks of 10, stopping at the first detection. Results: one JSON per candidate
in data/funnel/ (so the run resumes) and data/funnel.csv.
"""

import argparse
import ast
import csv
import glob
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import DATA_DIR  # noqa: E402
from mr_api import MRError, SandboxedMR, check_source  # noqa: E402
from run_mr import CONFIG, FollowupCache, TraceCache, agent_names, load_agent, run_agent, suite_range  # noqa: E402
from threshold import train_tau  # noqa: E402

CANDIDATE_DIR = os.path.join(DATA_DIR, "candidates")
FUNNEL_DIR = os.path.join(DATA_DIR, "funnel")
STAGES = ["extracted", "executes", "deterministic", "threshold", "detects", "no_val_fp"]


def normalise(code: str) -> str:
    """Canonical form for deduplication: AST round-trip (drops comments and formatting) without
    docstrings. Falls back to whitespace-stripped lines if the code doesn't parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "\n".join(line.strip() for line in code.splitlines() if line.strip() and not line.strip().startswith("#"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def discover(root: str) -> list[dict]:
    """All candidates under root, in (model, prompt, run, sample) order, with dedup marks."""
    rows = []
    for meta_path in glob.glob(os.path.join(root, "*", "*", "run*", "c*.json")):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        py = meta_path[:-5] + ".py"
        code = open(py, encoding="utf-8").read() if os.path.exists(py) else None
        rows.append({"model": meta["model"], "prompt": meta["prompt"], "run": meta["run"], "sample": meta["sample"],
                     "id": f"{meta['model']}_{meta['prompt']}_run{meta['run']}_c{meta['sample']}",
                     "path": py if code is not None else None,
                     "code_hash": hashlib.sha1(normalise(code).encode()).hexdigest()[:16] if code else None,
                     "output_tokens": meta.get("output_tokens"), "done_reason": meta.get("done_reason")})
    rows.sort(key=lambda r: (r["model"], r["prompt"], r["run"], r["sample"]))
    first = {}
    for r in rows:
        k = (r["model"], r["prompt"], r["code_hash"])
        r["duplicate_of"] = first.setdefault(k, r["id"]) if r["code_hash"] else None
        if r["duplicate_of"] == r["id"]:
            r["duplicate_of"] = None
    return rows


def _reason(e: Exception) -> str:
    lines = [ln for ln in str(e).strip().splitlines() if ln.strip()]
    return (lines[-1] if lines else type(e).__name__)[:300]


def mutant_order() -> list[str]:
    """Training mutants, easiest to detect first (most actions changed in the behaviour check)."""
    train = set(agent_names("train"))
    with open(os.path.join(DATA_DIR, "status_calibrated.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if f"{r['operator']}_{r['index']}" in train]
    rows.sort(key=lambda r: -float(r["pct_changed"]))
    return [f"{r['operator']}_{r['index']}" for r in rows]


def evaluate_candidate(cand: dict) -> dict:
    """Run the funnel on one candidate. Every sandbox process it starts is closed before returning,
    whichever stage fails and whether or not an exception escapes."""
    res = {k: cand[k] for k in ("id", "model", "prompt", "run", "sample", "code_hash", "duplicate_of")}
    res.update({s: False for s in STAGES}, fail_stage=None, fail_reason=None, tau=None,
               detected_mutant=None, mutant_checks=0, seconds={})
    opened: list[SandboxedMR] = []
    try:
        return _run_stages(cand, res, opened)
    finally:
        for mr in opened:
            mr.close()


def _open(cand: dict, opened: list) -> SandboxedMR:
    mr = SandboxedMR(cand["path"], key=cand["id"])
    opened.append(mr)
    return mr


def _run_stages(cand: dict, res: dict, opened: list) -> dict:
    cache = TraceCache()
    original = load_agent("original")
    key = cand["id"]

    def fail(stage, reason):
        res["fail_stage"], res["fail_reason"] = stage, reason
        return res

    def checked(mr, agent, suites, agent_key, followups=None):
        s, err = run_agent([mr], agent, suites, cache=cache, agent_key=agent_key, followups=followups)
        if err:
            raise MRError(err[key])
        return s[key]

    if cand["path"] is None:
        return fail("extracted", f"no code block (done_reason={cand.get('done_reason')})")
    res["extracted"] = True

    seed = CONFIG["seed"]
    t = time.time()
    try:
        with open(cand["path"], encoding="utf-8") as f:
            check_source(f.read())
        mr = _open(cand, opened)
        fu_first = FollowupCache(seed)
        first = checked(mr, original, [0], "original", fu_first)
    except MRError as e:
        return fail("executes", _reason(e))
    res["executes"], res["seconds"]["executes"] = True, round(time.time() - t, 1)

    t = time.time()
    try:
        fu_second = FollowupCache(seed)
        mr2 = _open(cand, opened)
        second = checked(mr2, original, [0], "original", fu_second)
        mr2.close()
    except MRError as e:
        return fail("deterministic", f"second run failed: {_reason(e)}")
    # Both caches already hold the follow-up states of their run, so transform is not called again
    if not np.array_equal(fu_first.get(mr, [0]), fu_second.get(mr2, [0])):
        return fail("deterministic", "follow-up states differ between two identical runs")
    if not np.array_equal(first, second):
        return fail("deterministic", "scores differ between two identical runs")
    # Fresh processes can't reveal state kept between calls (a counter, a mutated global): repeat the
    # run in the process that already ran once
    try:
        fu_again = FollowupCache(seed)
        again = checked(mr, original, [0], "original", fu_again)
    except MRError as e:
        return fail("deterministic", f"repeated run failed: {_reason(e)}")
    if not (np.array_equal(fu_first.get(mr, [0]), fu_again.get(mr, [0])) and np.array_equal(first, again)):
        return fail("deterministic", "results change when the same process runs again (state kept between calls)")
    res["deterministic"], res["seconds"]["deterministic"] = True, round(time.time() - t, 1)

    # Follow-up states don't depend on the agent: compute each suite set's once for stages 3-5
    followups = FollowupCache(seed)

    t = time.time()
    cfg = CONFIG["threshold"]
    train_suites = suite_range("train")
    try:
        scores = checked(mr, original, train_suites, "original", followups)
    except MRError as e:
        return fail("threshold", _reason(e))
    tr = train_tau(scores, cfg["lr_llm"], cfg["lr_down_ratio"], cfg["max_epochs"], cfg["decay"], seed=seed)
    res["threshold_info"] = {k: v for k, v in tr.items() if k != "history"}
    if not tr["converged"]:
        return fail("threshold", f"SGD did not reach FP = 0 on the training suites in {tr['epochs']} epochs")
    tau = res["tau"] = tr["tau"]
    res["threshold"], res["seconds"]["threshold"] = True, round(time.time() - t, 1)

    t = time.time()
    try:
        for name in mutant_order():
            agent = load_agent(name)
            for lo in range(0, len(train_suites), 10):
                res["mutant_checks"] += 1
                if np.any(checked(mr, agent, train_suites[lo : lo + 10], name, followups) > tau):
                    res["detected_mutant"] = name
                    break
            if res["detected_mutant"]:
                break
    except MRError as e:
        return fail("detects", _reason(e))
    res["seconds"]["detects"] = round(time.time() - t, 1)
    if res["detected_mutant"] is None:
        return fail("detects", "no training mutant detected")
    res["detects"] = True

    t = time.time()
    try:
        val = checked(mr, original, suite_range("validation"), "original", followups)
    except MRError as e:
        return fail("no_val_fp", _reason(e))
    n_fp = int(np.sum(val > tau))
    res["seconds"]["no_val_fp"] = round(time.time() - t, 1)
    if n_fp:
        return fail("no_val_fp", f"{n_fp} false positives on the validation suites")
    res["no_val_fp"] = True
    return res


def _worker(cand):
    import torch  # one torch thread per worker; parallelism comes from the pool
    torch.set_num_threads(1)
    out_path = os.path.join(cand["results_dir"], f"{cand['id']}.json")
    try:
        res = evaluate_candidate(cand)
    except Exception as e:  # noqa: BLE001 - a harness error must not stop the whole run
        res = {k: cand[k] for k in ("id", "model", "prompt", "run", "sample", "code_hash", "duplicate_of")}
        res.update({st: False for st in STAGES}, fail_stage="harness_error", fail_reason=f"{type(e).__name__}: {e}"[:300])
    res["valid"] = res["no_val_fp"]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def write_csv(rows, results, path):
    by_id = {r["id"]: r for r in results}
    out = []
    for r in rows:
        src = by_id.get(r["duplicate_of"] or r["id"], {})
        out.append({**{k: r[k] for k in ("id", "model", "prompt", "run", "sample", "code_hash", "duplicate_of",
                                          "output_tokens", "done_reason")},
                    **{s: src.get(s) for s in STAGES}, "valid": src.get("valid"),
                    "fail_stage": src.get("fail_stage"), "fail_reason": src.get("fail_reason"),
                    "tau": src.get("tau"), "detected_mutant": src.get("detected_mutant")})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default=CANDIDATE_DIR)
    parser.add_argument("--out", default=os.path.join(DATA_DIR, "funnel.csv"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--results_dir", default=FUNNEL_DIR, help="per-candidate result JSONs")
    parser.add_argument("--force", action="store_true", help="re-evaluate candidates that already have results")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    rows = discover(args.candidates)
    for r in rows:
        r["results_dir"] = args.results_dir
    todo = [r for r in rows if r["duplicate_of"] is None
            and (args.force or not os.path.exists(os.path.join(args.results_dir, f"{r['id']}.json")))]
    print(f"{len(rows)} candidates, {sum(r['duplicate_of'] is None for r in rows)} unique, {len(todo)} to evaluate")

    # Warm the trace cache for the original agent once, so workers don't all simulate it at the same time
    run_agent([], load_agent("original"), suite_range("train") + suite_range("validation"),
              cache=TraceCache(), agent_key="original")

    # ProcessPoolExecutor, not mp.Pool: Pool workers are daemonic and can't start the sandbox process
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for res in pool.map(_worker, todo):
            print(f"{res['id']}: {'VALID' if res['valid'] else 'fail at ' + res['fail_stage']}"
                  f"{'' if res['valid'] else ' - ' + str(res['fail_reason'])}", flush=True)

    results = []
    for r in rows:
        p = os.path.join(args.results_dir, f"{r['id']}.json")
        if r["duplicate_of"] is None and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                results.append(json.load(f))
    write_csv(rows, results, args.out)
    print(f"{sum(r.get('valid', False) for r in results)} valid of {len(results)} unique -> {args.out}")


if __name__ == "__main__":
    main()
