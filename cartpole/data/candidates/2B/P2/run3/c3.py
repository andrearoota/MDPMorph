import numpy as np

NAME = "Robustness to State Perturbations"


def transform(s0, rng):
    # Generate a perturbed state by adding small random noise to the source state.
    # This creates a related test case that tests the agent's robustness.
    noise = rng.uniform(-0.1, 0.1, size=4)
    return s0 + noise


def score(src, fu):
    # Run the agent on both source and follow-up episodes to get actions.
    # The relation is satisfied if the actions are consistent (i.e., same action taken).
    src_actions = src.actions.astype(int)
    fu_actions = fu.actions.astype(int)
    
    # Check if the first action from the source matches the first action from the follow-up.
    # If they differ, it indicates the policy is sensitive to state perturbations (violated).
    # We use a threshold to determine violation.
    if src_actions[0] != fu_actions[0]:
        return 1.0 
    else:
        return 0.0
