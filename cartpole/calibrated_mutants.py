"""Calibrated mutant set: 20 usable mutants per operator for the SACD CartPole actor.

mutants.py is the faithful port of the codebase operators; at this network scale GF/WS
collapse the policy to one action and NEB/NS almost never change an action. Here every
candidate starts from the original weights, draws its own strength, and is kept only if it is
usable on the states the original visits from the training suites (data/train_states.npz):
  - passes:       changes >= 1 greedy action,
  - not constant: does not output the same action in every state,
  - not duplicate: its action vector differs from every mutant already kept (any operator).
Candidates are drawn until 20 are kept or --max_candidates is reached.

Strengths (std = std of act_net.model.2.weight, 0.045 for the seed-10 agent), chosen from a sweep:
  GF   N(0, 0.5 std) noise on layer-2 weights (fixed sigma, as in the codebase's GF)
  WS   N(0, sigma) noise, sigma ~ U(0, 4 std) per mutant (random sigma, as in the codebase's WS)
  NEB  zero inputs 0..255 of n neurons of layer 2, n ~ log-uniform[4, 128]
  NS   swap n random neuron pairs (rows + bias) of layer 2, n ~ log-uniform[2, 64]
  NAI  negate 80 consecutive rows of layer 2 (weight + bias), random start
  LD   zero a contiguous slice of layer 2 (rows + bias), width ~ log-uniform[25, 300], random start
       (a fixed 100-wide slice gave only 16 distinct behaviours in 300 candidates)
  AFRm, LAm as in mutants.py
"""

import argparse
import copy
import csv
import hashlib
import os
import shutil

import numpy as np
import torch

from cache_states import load_states
from common import AGENT_DIR, MUTANT_DIR, batch_greedy, load_actor, load_mutant, save_mutant
from mutants import B2, HIDDEN, W2, afrm, lam

OUT_DIR = MUTANT_DIR + "_calibrated"


def log_uniform_int(rng, lo, hi):
    return int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))


def make_ops(std):
    def gf(sd, rng):
        sigma = 0.5 * std
        sd[W2] += torch.as_tensor(rng.normal(0, sigma, size=sd[W2].shape), dtype=sd[W2].dtype)
        return {"sigma": round(sigma, 5)}

    def ws(sd, rng):
        sigma = float(rng.uniform(0, 4)) * std
        sd[W2] += torch.as_tensor(rng.normal(0, sigma, size=sd[W2].shape), dtype=sd[W2].dtype)
        return {"sigma": round(sigma, 5)}

    def neb(sd, rng):
        n = log_uniform_int(rng, 4, 128)
        neurons = rng.choice(HIDDEN, n, replace=False)
        sd[W2][neurons, 0:256] = 0
        return {"n_neurons": n}

    def ns(sd, rng):
        n = log_uniform_int(rng, 2, 64)
        perm = rng.choice(HIDDEN, 2 * n, replace=False)
        a, b = perm[:n], perm[n:]
        w, bias = sd[W2].clone(), sd[B2].clone()
        sd[W2][a], sd[W2][b] = w[b], w[a]
        sd[B2][a], sd[B2][b] = bias[b], bias[a]
        return {"n_pairs": n}

    def nai(sd, rng):
        lo = int(rng.integers(0, HIDDEN - 80))
        sd[W2][lo : lo + 80] *= -1
        sd[B2][lo : lo + 80] *= -1
        return {"rows": f"{lo}:{lo + 80}"}

    def ld_(sd, rng):
        width = log_uniform_int(rng, 25, 300)
        lo = int(rng.integers(0, HIDDEN - width + 1))
        sd[W2][lo : lo + width] = 0
        sd[B2][lo : lo + width] = 0
        return {"rows": f"{lo}:{lo + width}"}

    return {"GF": gf, "WS": ws, "NEB": neb, "NS": ns, "NAI": nai, "LD": ld_}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_operator", type=int, default=20)
    parser.add_argument("--max_candidates", type=int, default=300)
    args = parser.parse_args()

    states, ref = load_states()
    original = load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
    weight_ops = make_ops(original.state_dict()[W2].std().item())

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    seen = {}  # action-vector hash -> mutant name
    kept, log = [], []

    for op in [*weight_ops, "AFRm", "LAm"]:
        rng = np.random.default_rng(0)
        n_kept = 0
        for cand in range(1, args.max_candidates + 1):
            if n_kept == args.per_operator:
                break
            actor, kwargs = original, {}
            if op in weight_ops:
                actor = copy.deepcopy(original)
                sd = actor.state_dict()  # shares storage with the actor
                with torch.no_grad():
                    params = weight_ops[op](sd, rng)
            elif op == "AFRm":
                kwargs["relu_off"], params = afrm(rng, cand)
            else:
                kwargs["extra"], params = lam(rng, cand)

            path = os.path.join(OUT_DIR, op, f"mutant_{op}_{n_kept + 1}.pht")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            save_mutant(path, actor, operator=op, index=n_kept + 1, candidate=cand, params=params, **kwargs)
            acts = batch_greedy(load_mutant(path), states)

            changed = int((acts != ref).sum())
            h = hashlib.sha1(acts.tobytes()).hexdigest()
            if changed == 0:
                verdict = "no_change"
            elif len(np.unique(acts)) == 1:
                verdict = "constant"
            elif h in seen:
                verdict = f"duplicate_of_{seen[h]}"
            else:
                verdict = "kept"
            log.append({"operator": op, "candidate": cand, "params": params, "changed_actions": changed,
                        "pct_changed": round(100 * changed / len(states), 4), "verdict": verdict})
            if verdict == "kept":
                n_kept += 1
                seen[h] = f"{op}_{n_kept}"
                kept.append({"operator": op, "index": n_kept, "path": os.path.relpath(path, OUT_DIR), "params": params})
            else:
                os.remove(path)

        tried = sum(r["operator"] == op for r in log)
        verdicts = [r["verdict"] for r in log if r["operator"] == op]
        print(f"{op:5s} kept {n_kept:>2d}/{args.per_operator} from {tried:>3d} candidates "
              f"(no_change {verdicts.count('no_change')}, constant {verdicts.count('constant')}, "
              f"duplicate {sum(v.startswith('duplicate') for v in verdicts)})")

    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["operator", "index", "path", "params"])
        writer.writeheader()
        writer.writerows(kept)
    with open(os.path.join(OUT_DIR, "candidates.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    print(f"{len(kept)} mutants written to {OUT_DIR}")


if __name__ == "__main__":
    main()
