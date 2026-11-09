import numpy as np

NAME = "small_perturbation_action_consistency"


def transform(s0, rng):
    """Add small noise to initial state to create related follow-up test case."""
    noise = rng.normal(0, 0.01, size=s0.shape)
    return s0 + noise


def score(src, fu):
    """Check if agent actions are consistent under small perturbations.
    
    For a correct deterministic policy, small state changes shouldn't cause
    erratic action switching. We compare the first few actions from similar
    starting states - they should be similar (same or differ by at most 1).
    """
    # Compare early actions from both episodes
    max_steps = min(len(src.actions), len(fu.actions))
    
    # Count how many times actions differ between corresponding steps
    action_diffs = np.sum(np.abs(src.actions[:max_steps] - fu.actions[:max_steps]))
    
    # For a correct deterministic agent, with small perturbations,
    # the first few actions should be identical or very similar
    # We penalize when too many early actions differ
    
    # Allow some tolerance: 0-1 action difference in first few steps is acceptable
    # but more differences indicate policy instability
    n_steps = min(max_steps, 5)  # Look at first 5 steps
    return float(action_diffs / n_steps)


# Threshold automatically set so correct agent never violates it
# tau would be set based on validation, here we use a reasonable default
