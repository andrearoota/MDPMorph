import numpy as np

NAME = "Action Symmetry"


def transform(s0, rng):
    # Create a symmetric initial state by negating all components.
    # The environment physics are symmetric under sign inversion of the state vector.
    return -s0.copy()


def score(src, fu):
    # Check if the first actions are inverses (0 vs 1).
    # A valid agent should choose opposite actions for s and -s.
    # We check the first action since noise in transitions prevents state matching at later steps.
    if len(src.actions) > 0:
        a_src = src.actions[0]
        a_fu = fu.actions[0]
        # Expected sum is 1 (0 + 1). If not, it's a violation.
        return float(a_src + a_fu != 1.0)
    else:
        # If no actions were taken, the relation cannot be verified meaningfully, 
        # treated as a potential violation or error.
        return 1.0
