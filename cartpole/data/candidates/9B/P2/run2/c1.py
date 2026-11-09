import numpy as np

NAME = "reflection_symmetry"


def transform(s0, rng):
    # Negate all observations to create a reflected environment state
    # This tests if the agent responds symmetrically to position/angle inversions
    return -s0.copy()


def score(src, fu):
    # Count timesteps where actions are identical (violates reflection symmetry)
    # Under correct behavior, actions should be opposite in reflected states
    n_steps = min(len(src.actions), len(fu.actions))
    violations = np.sum(src.actions[:n_steps] == fu.actions[:n_steps])
    return float(violations)
