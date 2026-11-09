import numpy as np
import math

NAME = "reflection_action_symmetry"


def transform(s0, rng):
    # Reflect cart position and pole angle to test policy symmetry under state transformation
    s1 = s0.copy()
    s1[0] = -s0[0]  # Cart position reflection
    s1[2] = -s0[2]  # Pole angle reflection
    return s1


def score(src, fu):
    # For a symmetric policy under state reflection, actions should be inverted
    # Violation occurs when actions are identical instead of flipped
    violations = 0.0
    max_len = min(len(src.actions), len(fu.actions))
    
    if max_len == 0:
        return 0.0
    
    for i in range(max_len):
        if src.actions[i] == fu.actions[i]:
            # Actions didn't flip as expected under state reflection
            violations += 1.0
    
    return violations / max_len
