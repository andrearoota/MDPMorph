import numpy as np

NAME = "pole_angle_symmetry"


def transform(s0, rng):
    # Negate pole-related observations while keeping cart variables unchanged
    fu = s0.copy()
    fu[2] = -s0[2]  # Pole angle negated
    fu[3] = -s0[3]  # Pole angular velocity negated
    return fu


def score(src, fu):
    # Compare actions at corresponding states where pole observations are negated
    # For a correct agent, action in src should be opposite to action in fu
    # when both start from symmetric states
    
    # Check if the agents take opposite actions at similar early states
    max_steps = min(len(src.states), len(fu.states))
    
    # Compare actions at steps where we can meaningfully compare
    # We look at first few actions to avoid drift effects
    n_compare = min(10, max_steps)
    
    violations = 0.0
    
    for t in range(n_compare):
        if t >= len(src.actions) or t >= len(fu.actions):
            break
            
        src_action = src.actions[t]
        fu_action = fu.actions[t]
        
        # For symmetric states, actions should be opposite (0↔1)
        # Measure how much they differ from the ideal opposite relationship
        if src_action == 0 and fu_action != 1:
            violations += 1.0
        elif src_action == 1 and fu_action != 0:
            violations += 1.0
            
    return violations / n_compare if n_compare > 0 else 0.0
