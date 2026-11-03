"""Behaviour check: a mutant is usable only if it changes at least one action of the
original agent on the training suites (T0-T29).

The original agent is rolled out deterministically and noise-free from all 3,000 training
initial states; every visited state is kept, and each mutant's greedy action is compared
with the original's on those states. Mutant returns from the 100 starts of T0 are recorded
as context (how strongly the mutant breaks the task).
"""

import argparse
import csv
import json
import os

import numpy as np

from common import AGENT_DIR, DATA_DIR, MUTANT_DIR, SUITE_DIR, MutantActor, batch_greedy, load_actor, load_mutant, make_env, read_suite


def lockstep_rollouts(actor, inits: np.ndarray, max_steps: int = 500):
    """Deterministic episodes from many initial states at once. Returns (visited states, returns)."""
    envs = [make_env() for _ in inits]
    states = np.array(inits, dtype=np.float32)
    for env, s in zip(envs, inits):
        env.reset(seed=0)
        env.unwrapped.state = np.array(s, dtype=np.float64)
    alive = np.ones(len(inits), dtype=bool)
    returns = np.zeros(len(inits))
    visited = []
    for _ in range(max_steps):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        visited.append(states[idx].copy())
        actions = batch_greedy(actor, states[idx])
        for k, a in zip(idx, actions):
            s, r, term, trunc, _ = envs[k].step(int(a))
            states[k] = s
            returns[k] += r
            if term or trunc:
                alive[k] = False
    return np.concatenate(visited), returns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutant_dir", default=MUTANT_DIR)
    parser.add_argument("--out", default=os.path.join(DATA_DIR, "status.csv"))
    args = parser.parse_args()

    with open(os.path.join(SUITE_DIR, "split.json"), encoding="utf-8") as f:
        train_ids = json.load(f)["train"]
    inits = np.concatenate([read_suite(i) for i in train_ids])

    original = load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
    states, orig_returns = lockstep_rollouts(original, inits)
    ref_actions = batch_greedy(original, states)
    print(f"original: {len(inits)} starts, {len(states)} visited states, "
          f"return mean {orig_returns.mean():.1f}, {np.mean(orig_returns == 500):.1%} at 500")

    # End-to-end check: the original wrapped as a mutant changes no action
    assert (batch_greedy(MutantActor(original), states) != ref_actions).sum() == 0

    rows = []
    with open(os.path.join(args.mutant_dir, "manifest.csv"), encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    for m in manifest:
        mutant = load_mutant(os.path.join(args.mutant_dir, m["path"]))
        changed = int((batch_greedy(mutant, states) != ref_actions).sum())
        _, rets = lockstep_rollouts(mutant, read_suite(train_ids[0]))
        rows.append({
            "operator": m["operator"],
            "index": m["index"],
            "passes": int(changed > 0),
            "changed_actions": changed,
            "pct_changed": round(100 * changed / len(states), 4),
            "mean_return_T0": round(float(rets.mean()), 1),
        })
        print(f"{m['operator']:5s} {m['index']:>2s} changed {changed:>8d} ({rows[-1]['pct_changed']:.3f}%) return {rets.mean():6.1f}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\noperator  pass/total  median %changed  median return")
    for op in dict.fromkeys(r["operator"] for r in rows):
        sub = [r for r in rows if r["operator"] == op]
        print(f"{op:8s}  {sum(r['passes'] for r in sub):>2d}/{len(sub)}  "
              f"{np.median([r['pct_changed'] for r in sub]):>14.3f}  {np.median([r['mean_return_T0'] for r in sub]):>13.1f}")
    print(f"TOTAL     {sum(r['passes'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
