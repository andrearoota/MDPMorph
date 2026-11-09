import numpy as np

NAME = "CartPole Symmetry"


def transform(s0, rng):
    # Negate all state components to create the symmetric test case.
    # The environment physics are symmetric under negation of position, velocity, angle, and angular velocity.
    return -s0.copy()


def score(src, fu):
    # Check if source and follow-up states are effectively identical (s0 approx 0).
    init_src = src.states[0]
    init_fu = fu.states[0]
    
    is_symmetric_state = np.allclose(init_src, init_fu)
    
    violations = 0
    
    # Iterate through actions up to the length of the shorter episode
    min_len = min(src.length, fu.length)
    
    for t in range(min_len):
        if not is_symmetric_state:
            # For distinct symmetric states (s and -s), actions should be bitwise NOT (sum to 1).
            # e.g., Action 0 (Left) on s implies Action 1 (Right) on -s.
            if src.actions[t] + fu.actions[t] != 1:
                violations += 1
        else:
            # For identical initial states, actions must match exactly.
            if src.actions[t] != fu.actions[t]:
                violations += 1
    
    # Length mismatch is also a violation of symmetry for the environment physics.
    # A correct agent should produce episodes of equal length due to symmetric boundaries and dynamics.
    if src.length != fu.length:
        violations += 100
        
    return float(violations)
