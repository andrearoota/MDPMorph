import numpy as np

NAME = "small_state_perturbation"


def transform(s0, rng):
    """Add small bounded noise to initial state for perturbed test case."""
    s1 = s0.copy()
    # Add noise in [-0.02, 0.02] scaled by observation bounds
    noise = rng.uniform(-0.02, 0.02, size=(4,))
    return np.clip(s1 + noise, -4.8, 4.8)


def score(src, fu):
    """Measure action difference for first few steps; larger means more violated."""
    n_steps = min(len(src.actions), len(fu.actions))
    # Count positions where actions differ in the early episode
    diff_count = np.sum(src.actions[:n_steps] != fu.actions[:n_steps])
    # Normalize by number of steps compared
    return float(diff_count / n_steps) if n_steps > 0 else 0.0
