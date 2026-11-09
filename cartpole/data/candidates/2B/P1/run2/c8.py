import numpy as np

NAME = "action_consistency_with_observation_perturbation"


def transform(s0, rng):
    # Generate a new initial state with perturbed observations using the provided RNG
    # The original s0 is kept unchanged for comparison
    return np.random.uniform(-0.05, 0.05, size=(4,))


def score(src, fu):
    # Calculate how strongly the relation is violated based on action consistency
    src_actions = src.actions[0]
    fu_actions = fu.actions[0]
    
    # Normalize actions (0 or 1)
    src_norm = np.array([src_actions[0], 1 - src_actions[0]])
    fu_norm = np.array([fu_actions[0], 1 - fu_actions[0]])
    
    # Calculate cosine similarity or simple difference
    diff_score = abs(src_norm[0] - fu_norm[0]) + abs(src_norm[1] - fu_norm[1]) / 2
    
    # If the actions are consistently different, it suggests a policy flip due to corruption.
    # A higher score means more violation (less consistent behavior).
    
    return diff_score
