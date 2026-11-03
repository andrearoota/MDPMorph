"""CartPole/SACD port of the eight operators in Metamorphic/mutant/Mutant_*/.

The originals target a TD3 actor with 256-unit hidden layers; the SACD actor has
act_net.model.0 (4->512), act_net.model.2 (512->512), discrete_net.0 (512->2), so neuron
index ranges are doubled. Faithful to the originals unless noted:

  GF   N(0, 1.5) noise on act_net.model.2.weight                      (cumulative, as original)
  WS   N(0, sigma ~ U(0,1)) noise on act_net.model.2.weight           (cumulative, as original)
  NEB  zero inputs 0..255 of one random neuron in 0..255 of layer 2   (cumulative, as original)
  NS   swap two random neurons (rows + bias) in 0..255 of layer 2     (cumulative, as original)
  NAI  negate rows [20i, 20i+80) of layer 2 weight and bias           (original crashes: `a` undefined)
  LD   zero a random 100-neuron slice of layer 2 (rows + bias)        (original zeroes the same slice -> 20 identical mutants)
  AFRm skip ReLU on 100 random hidden neurons in both hidden layers   (original saves the unmodified critic)
  LAm  random Linear(512, 512) inserted before the discrete head      (original writes a 256x256 layer into the output slot)

`--mode fresh` starts every mutant from the original weights (no accumulation) for comparison.
"""

import argparse
import copy
import hashlib
import csv
import os

import numpy as np
import torch

from common import AGENT_DIR, MUTANT_DIR, load_actor, load_mutant, save_mutant

W2, B2 = "act_net.model.2.weight", "act_net.model.2.bias"
HIDDEN = 512


def gf(sd, rng, i):
    sd[W2] += torch.as_tensor(rng.normal(0, 1.5, size=sd[W2].shape), dtype=sd[W2].dtype)
    return {"sigma": 1.5}


def ws(sd, rng, i):
    sigma = float(rng.random())
    sd[W2] += torch.as_tensor(rng.normal(0, sigma, size=sd[W2].shape), dtype=sd[W2].dtype)
    return {"sigma": round(sigma, 4)}


def neb(sd, rng, i):
    j = int(rng.integers(0, 2 * 127))
    sd[W2][j, 0 : 2 * 128] = 0
    return {"neuron": j}


def ns(sd, rng, i):
    a, b = (int(x) for x in rng.choice(np.arange(0, 2 * 127), 2, replace=False))
    sd[W2][[a, b], :] = sd[W2][[b, a], :]
    sd[B2][[a, b]] = sd[B2][[b, a]]
    return {"neurons": f"{a};{b}"}


def nai(sd, rng, i):
    lo, hi = 20 * i, 20 * i + 80
    sd[W2][lo:hi] *= -1
    sd[B2][lo:hi] *= -1
    return {"rows": f"{lo}:{hi}"}


def ld(sd, rng, i):
    lo = int(rng.integers(0, HIDDEN - 100))
    sd[W2][lo : lo + 100] = 0
    sd[B2][lo : lo + 100] = 0
    return {"rows": f"{lo}:{lo + 100}"}


def afrm(rng, i):
    relu_off = torch.zeros(HIDDEN, dtype=torch.bool)
    relu_off[rng.choice(HIDDEN, 100, replace=False)] = True
    return relu_off, {"n_neurons": 100}


def lam(rng, i):
    torch.manual_seed(int(rng.integers(0, 2**31)))
    return torch.nn.Linear(HIDDEN, HIDDEN), {"init": "pytorch default"}


WEIGHT_OPS = {"GF": (gf, True), "WS": (ws, True), "NEB": (neb, True), "NS": (ns, True), "NAI": (nai, False), "LD": (ld, False)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_mutants", type=int, default=20)
    parser.add_argument("--mode", choices=["original", "fresh"], default="original")
    args = parser.parse_args()

    out_root = MUTANT_DIR if args.mode == "original" else MUTANT_DIR + "_fresh"
    original = load_actor(os.path.join(AGENT_DIR, "SACD_actor.pht"))
    rows = []

    for op, (fn, cumulative) in WEIGHT_OPS.items():
        rng = np.random.default_rng(0)
        actor = copy.deepcopy(original)
        for i in range(1, args.num_mutants + 1):
            if not (cumulative and args.mode == "original"):
                actor = copy.deepcopy(original)
            sd = actor.state_dict()  # tensors share storage with the actor, so edits apply in place
            with torch.no_grad():
                params = fn(sd, rng, i)
            path = os.path.join(out_root, op, f"mutant_{op}_{i}.pht")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            save_mutant(path, actor, operator=op, index=i, params=params)
            rows.append({"operator": op, "index": i, "path": os.path.relpath(path, out_root), **{"params": params}})

    for op, fn in {"AFRm": afrm, "LAm": lam}.items():
        rng = np.random.default_rng(0)
        for i in range(1, args.num_mutants + 1):
            struct, params = fn(rng, i)
            kwargs = {"relu_off": struct} if op == "AFRm" else {"extra": struct}
            path = os.path.join(out_root, op, f"mutant_{op}_{i}.pht")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            save_mutant(path, original, operator=op, index=i, params=params, **kwargs)
            rows.append({"operator": op, "index": i, "path": os.path.relpath(path, out_root), "params": params})

    with open(os.path.join(out_root, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["operator", "index", "path", "params"])
        writer.writeheader()
        writer.writerows(rows)

    # Sanity: every mutant loads, and no two mutants of one operator are identical
    for op in [*WEIGHT_OPS, "AFRm", "LAm"]:
        blobs = [torch.load(os.path.join(out_root, r["path"])) for r in rows if r["operator"] == op]
        for blob in blobs:
            load_mutant(os.path.join(out_root, op, f"mutant_{op}_{blob['index']}.pht"))
        sigs = set()
        for b in blobs:
            tensors = [b["actor"][W2], b["actor"][B2]]
            if b["relu_off"] is not None:
                tensors.append(b["relu_off"])
            if b["extra"] is not None:
                tensors.append(b["extra"]["weight"])
            sigs.add(hashlib.sha1(b"".join(t.numpy().tobytes() for t in tensors)).hexdigest())
        status = "OK" if len(sigs) == len(blobs) else f"ONLY {len(sigs)} DISTINCT"
        print(f"{op:5s} {len(blobs)} mutants, {status}")
    print(f"{len(rows)} mutants written to {out_root}")


if __name__ == "__main__":
    main()
