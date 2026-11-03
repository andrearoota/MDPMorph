"""Follow-up to behaviour_check.py: flag constant-action mutants and behavioural duplicates
(identical action vectors on all visited training states)."""

import csv
import hashlib
import json
import os
import sys

import numpy as np

from behaviour_check import lockstep_rollouts
from common import AGENT_DIR, MUTANT_DIR, SUITE_DIR, batch_greedy, load_actor, load_mutant, read_suite

mutant_dir = sys.argv[1] if len(sys.argv) > 1 else MUTANT_DIR
with open(os.path.join(SUITE_DIR, "split.json"), encoding="utf-8") as f:
    inits = np.concatenate([read_suite(i) for i in json.load(f)["train"]])
original = load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
states, _ = lockstep_rollouts(original, inits)
ref = batch_greedy(original, states)
with open(os.path.join(mutant_dir, "manifest.csv"), encoding="utf-8") as f:
    manifest = list(csv.DictReader(f))

seen, per_op = {}, {}
for m in manifest:
    acts = batch_greedy(load_mutant(os.path.join(mutant_dir, m["path"])), states)
    passes = bool((acts != ref).any())
    constant = len(np.unique(acts)) == 1
    h = hashlib.sha1(acts.tobytes()).hexdigest()
    dup = h in seen
    seen.setdefault(h, f"{m['operator']}_{m['index']}")
    s = per_op.setdefault(m["operator"], {"pass": 0, "constant": 0, "dup": 0, "usable": 0})
    s["pass"] += passes
    s["constant"] += passes and constant
    s["dup"] += passes and not constant and dup
    s["usable"] += passes and not constant and not dup

print("operator  pass  constant-action  duplicate  usable")
for op, s in per_op.items():
    print(f"{op:8s}  {s['pass']:>4d}  {s['constant']:>15d}  {s['dup']:>9d}  {s['usable']:>6d}")
tot = {k: sum(s[k] for s in per_op.values()) for k in ("pass", "constant", "dup", "usable")}
print(f"TOTAL     {tot['pass']:>4d}  {tot['constant']:>15d}  {tot['dup']:>9d}  {tot['usable']:>6d}")
