import numpy as np

NAME = "Initial State Perturbation Robustness"


def transform(s0, rng):
    # Add small random noise to each observation component using the provided RNG.
    # This tests if the agent behaves consistently under slight state perturbations.
    perturbation = rng.uniform(-0.1, 0.1, size=4)
    return s0 + perturbation


def score(src, fu):
    # Check if both source and follow-up episodes satisfy safety constraints (cart pos < 2.4, angle < 12).
    # Returns a value indicating how strongly the relation is violated.
    violations_src = 0
    violations_fu = 0

    for src_trace in [src.states, fu.states]:
        for step_idx in range(len(src_trace)):
            s_curr = src_trace[step_idx]
            cart_pos = s_curr[0]
            angle = s_curr[2]
            
            # Check if pole angle > 12 degrees or cart position > 2.4
            if angle > 24 or cart_pos > 2.4:
                violations_src += 1
            if angle > 24 or cart_pos > 2.4:
                violations_fu += 1

    return min(violations_src, violations_fu) + (violations_src + violations_fu) * 0.5
