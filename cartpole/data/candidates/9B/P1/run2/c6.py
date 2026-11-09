import numpy as np

NAME = "numerical_stability"


def transform(s0, rng):
    # Add extremely small perturbation at numerical precision level
    # This tests if the policy is stable against floating-point noise
    return s0 + 1e-12 * np.ones_like(s0)


def score(src, fu):
    # For a deterministic agent with stable weights, actions should match
    # for numerically-close states. Return violation score based on action difference.
    if src.length == 0 or fu.length == 0:
        return 0.0
    
    action_diff = abs(src.actions[0] - fu.actions[0])
    # Violation score: larger if actions differ for nearly-identical states
    return float(action_diff) * 10.0
