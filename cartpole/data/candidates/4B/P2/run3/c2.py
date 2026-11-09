import numpy as np

NAME = "Action Symmetry under State Inversion"


def transform(s0, rng):
    # Transform the initial state by negating all elements.
    # This creates a symmetric test case s0' = -s0.
    # Physics is symmetric with respect to this transformation combined with action inversion.
    return -s0


def score(src, fu):
    # Check if the action sequence of the follow-up episode is the inverse of the source.
    # For a correctly trained agent on this symmetric environment, actions should satisfy:
    # src.actions[t] + fu.actions[t] == 1 for all steps t where both episodes exist.
    violations = 0
    min_len = min(len(src.actions), len(fu.actions))
    for t in range(min_len):
        if src.actions[t] + fu.actions[t] != 1:
            violations += 1
    return violations
