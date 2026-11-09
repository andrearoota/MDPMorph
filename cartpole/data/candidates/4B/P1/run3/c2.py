import numpy as np

NAME = "CartPole State Symmetry Action Inversion"


def transform(s0, rng):
    # Create a mirrored state by negating all components.
    # This tests if the policy is symmetric with respect to state inversion.
    return -s0


def score(src, fu):
    # Relation: For a correctly trained deterministic agent on a symmetric environment,
    # the actions taken in the follow-up episode (mirrored state) should be the bitwise inverse
    # of the actions taken in the source episode. Additionally, the episode lengths should match.
    
    violations = 0
    
    # Check length symmetry
    if src.length != fu.length:
        violations += abs(src.length - fu.length)
        
    # Check action sequence symmetry up to the minimum length
    min_steps = min(src.length, fu.length)
    for t in range(min_steps):
        # Extract action value (ensure it's treated as scalar/int)
        src_act = int(src.actions[t])
        fu_act = int(fu.actions[t])
        
        # Actions should sum to 1 (i.e., 0 <-> 1)
        if src_act + fu_act != 1:
            violations += 1
            
    return float(violations)
