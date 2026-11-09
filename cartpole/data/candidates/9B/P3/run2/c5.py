import numpy as np

NAME = "action_stability_under_perturbation"


def transform(s0, rng):
    # Add small random perturbation to all observations
    eps = 0.05
    s0_prime = s0 + eps * rng.standard_normal(4)
    return s0_prime


def score(src, fu):
    # For a correctly trained deterministic policy, actions at step 0 
    # should be identical for nearly identical initial states.
    # This detects corrupted network weights or activations that cause
    # erratic behavior under small input changes.
    action_diff = abs(src.actions[0] - fu.actions[0])
    return float(action_diff)
