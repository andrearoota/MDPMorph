import numpy as np
import math

NAME = "SymmetryAction"


def transform(s0, rng):
    # Exploit the physical symmetry of CartPole: negating all state components 
    # corresponds to a mirrored environment where actions should be flipped.
    return -s0


def score(src, fu):
    # Check if the action taken at step 0 is flipped relative to the source.
    # For a correct agent respecting symmetry: pi(-s) = 1 - pi(s).
    # Since actions are in {0, 1}, this implies src.actions[0] + fu.actions[0] == 1.
    try:
        a_src = int(src.actions[0])
        a_fu = int(fu.actions[0])
        # Violation score is 0 if sum is 1 (correct), and 1 if sum is 0 or 2 (incorrect).
        return float(abs(a_src + a_fu - 1))
    except Exception:
        return 1.0
