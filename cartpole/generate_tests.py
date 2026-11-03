"""CartPole version of Metamorphic/test suite/generate_tests.py.

Each test case is a CartPole initial state (cart position, cart velocity, pole angle,
pole angular velocity), drawn like CartPole.reset(): U(-0.05, 0.05) per dimension.
Suites T0-T29 train thresholds, T30-T39 validate candidate MRs, T40-T49 are held out.
"""

import argparse
import json
import os

import numpy as np

from common import SUITE_DIR

parser = argparse.ArgumentParser(description="Generate random CartPole test suites.")
parser.add_argument("--num_suites", type=int, default=50, help="Number of test suites to generate.")
parser.add_argument("--num_cases", type=int, default=100, help="Number of test cases per suite.")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
os.makedirs(SUITE_DIR, exist_ok=True)

for i in range(args.num_suites):
    test_cases = rng.uniform(-0.05, 0.05, size=(args.num_cases, 4))
    np.savetxt(os.path.join(SUITE_DIR, f"T{i}.txt"), test_cases, fmt="%.6f", delimiter=" ")

split = {
    "train": list(range(0, 30)),
    "validation": list(range(30, 40)),
    "test": list(range(40, 50)),
    "seed": args.seed,
}
with open(os.path.join(SUITE_DIR, "split.json"), "w", encoding="utf-8") as f:
    json.dump(split, f, indent=1)

print(f"{args.num_suites} suites x {args.num_cases} cases written to {SUITE_DIR}")
