import numpy as np

NAME = "Symmetric State Action Inversion"


def transform(s0, rng):
    # Negate all state components to create a symmetric test case.
    # The CartPole environment is symmetric under negation of states and inversion of actions.
    return -s0.copy()


def score(src, fu):
    # Relation: For the inverted state, actions should be bitwise NOT of original.
    # And episode lengths/rewards should match due to symmetry.
    
    violation_score = 0.0
    
    # Check length equality (should be equal for symmetric states)
    if src.length != fu.length:
        violation_score += abs(src.length - fu.length) * 100
    else:
        # Only check actions and rewards if lengths match to avoid shape errors
        # Check actions symmetry: a_src + a_fu == 1 at every step
        action_mismatches = np.sum((src.actions + fu.actions != 1).astype(int))
        violation_score += action_mismatches * 10
        
        # Check rewards equality (should be identical since all +1 and same length)
        reward_mismatches = np.sum(src.rewards != fu.rewards)
        violation_score += reward_mismatches * 10
    
    return float(violation_score)
