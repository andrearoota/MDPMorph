import numpy as np

NAME = "deterministic_policy_consistency"


def transform(s0, rng):
    # Add tiny perturbation to create a related but different initial state
    # This tests if the agent's deterministic policy is continuous with respect to state
    return s0 + rng.uniform(-1e-5, 1e-5, size=s0.shape)


def score(src, fu):
    # For a correctly trained deterministic agent, first actions from nearly identical states should match
    # Return infinity (max violation) if actions differ, otherwise 0 (satisfied)
    return float('inf') if src.actions[0] != fu.actions[0] else 0.0
