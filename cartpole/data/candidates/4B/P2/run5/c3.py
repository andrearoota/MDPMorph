import numpy as np

NAME = "Input Perturbation Action Consistency"


def transform(s0, rng):
    # Create a copy of the initial state to avoid modifying the original
    s1 = s0.copy()
    
    # Select one dimension to perturb using the provided RNG
    idx = rng.integers(0, 4)
    
    # Add a small random perturbation. 
    # Since starting states are in (-0.05, 0.05), a perturbation of 1e-4 is very small.
    # This ensures the follow-up state is extremely close to the source state,
    # testing if the agent's policy (action selection) is stable/continuous.
    eps = 1e-4
    val = rng.uniform(-eps, eps)
    
    s1[idx] += val
    
    return s1


def score(src, fu):
    # Relation: For two nearly identical initial states, the agent should take the same action at step 0.
    # The source state and follow-up state are perturbed by a very small amount (eps = 1e-4).
    # A correctly trained agent should have a stable policy in this region, so actions[0] should match.
    # A faulty agent (e.g., corrupted weights) might output different actions for arbitrarily close inputs.
    
    src_action = src.actions[0]
    fu_action = fu.actions[0]
    
    if src_action != fu_action:
        return 1.0
    else:
        return 0.0
