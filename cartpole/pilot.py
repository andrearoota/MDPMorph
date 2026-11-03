"""Week-2 pilot and go/no-go (plan A7).

  python pilot.py noise     # pick eps: largest candidate with >= 95% of training starts at 500
  python pilot.py baseline  # after thresholds: FP on validation suites, training-mutant detection

Writes the chosen eps into config.yaml and the go/no-go table into data/pilot.json.
"""

import json
import os
import re
import sys
import time

import numpy as np

from common import DATA_DIR, REPO_ROOT, read_suite
from evaluate import detected_mutants, load_thresholds, violation_rates
from run_mr import CONFIG, agent_names, baseline_mrs, case_keys, load_agent, run, suite_range
from vec_env import noise_seed, simulate

EPS_CANDIDATES = [1e-4, 3e-4, 1e-3, 3e-3]
CONFIG_PATH = os.path.join(REPO_ROOT, "cartpole", "config.yaml")


def pick_noise():
    suites = suite_range("train")
    inits = np.concatenate([read_suite(s) for s in suites])
    seeds = [noise_seed(CONFIG["seed"], s, c, "source") for s, c in case_keys(suites)]
    actor = load_agent("original")
    chosen = None
    for eps in EPS_CANDIDATES:
        frac = float(np.mean(simulate(actor, inits, eps, seeds).lengths == 500))
        print(f"eps {eps:g}: {frac:.1%} of {len(inits)} training starts reach 500")
        if frac >= 0.95:
            chosen = eps
    with open(CONFIG_PATH, encoding="utf-8") as f:
        text = f.read()
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write(re.sub(r"^noise_eps: .*?(\s+#)", f"noise_eps: {chosen}\\1", text, count=1, flags=re.M))
    print(f"noise_eps = {chosen} written to config.yaml")


def check_baseline():
    mrs = baseline_mrs()
    taus = load_thresholds([m.NAME for m in mrs])
    report = {}

    val = suite_range("validation")
    scores, _ = run(mrs, ["original"], val)
    for r in violation_rates(scores, taus, val):
        report.setdefault(r["mr"], {"validation_fp_suites": 0})
        report[r["mr"]]["validation_fp_suites"] += r["violation_rate"] > 0

    train_mutants = agent_names("train")
    t = time.time()
    scores, _ = run(mrs, train_mutants, suite_range("train"))
    elapsed = time.time() - t
    det = detected_mutants(violation_rates(scores, taus, suite_range("train")), train_mutants)
    for m in mrs:
        report[m.NAME]["training_mutants_detected"] = len(det.get(m.NAME, ()))
        report[m.NAME]["go"] = report[m.NAME]["validation_fp_suites"] == 0 and report[m.NAME]["training_mutants_detected"] > 0
    report["_timing"] = {"train_mutants_x_train_suites_s": elapsed,
                         "estimated_heldout_eval_s": elapsed * 10 / 30}

    with open(os.path.join(DATA_DIR, "pilot.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    for name, r in report.items():
        if not name.startswith("_"):
            print(f"{name:6s} validation FP suites {r['validation_fp_suites']:>2d}/10  "
                  f"training mutants detected {r['training_mutants_detected']:>2d}/80  {'GO' if r['go'] else 'NO-GO'}")
    print(f"80 mutants x 30 suites x 9 MRs: {elapsed:.0f}s; held-out estimate {elapsed / 3:.0f}s")


if __name__ == "__main__":
    {"noise": pick_noise, "baseline": check_baseline}[sys.argv[1]]()
