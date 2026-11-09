import numpy as np

NAME = "Action Sequence Symmetry"


def transform(s0, rng):
    """
    Transform the initial state s0 by negating the pole angle and angular velocity.
    This creates a symmetric state (mirror image) with respect to the CartPole physics.
    
    Args:
        s0: numpy array of shape (4,), containing cart position, cart velocity, 
             pole angle, pole angular velocity.
        rng: numpy.random.Generator for any randomness.
        
    Returns:
        numpy array of shape (4,), the follow-up initial state.
    """
    # Create a copy to avoid modifying s0 directly if needed, though not strictly required
    s1 = s0.copy()
    
    # Negate pole angle (index 2) and angular velocity (index 3)
    # This preserves the physics symmetry of the problem.
    # Using rng to ensure we don't just copy, although the transformation is deterministic.
    # We use rng for a small random shift in cart position to keep it non-trivial 
    # while maintaining the symmetry property on angle/velocity which drives action.
    # Actually, adding noise breaks symmetry of x/vx. So just negate 2 and 3.
    
    s1[2] = -s0[2]
    s1[3] = -s0[3]
    
    return s1


def score(src, fu):
    """
    Check if the actions are symmetric (bitwise negated) between source and follow-up episodes.
    Specifically, we check the first action as it is most robust to environment noise accumulation.
    
    Args:
        src: Trace object from source episode.
        fu:  Trace object from follow-up episode.
        
    Returns:
        float: Score of violation. 0 if satisfied (correct agent), >0 otherwise.
    """
    # Relation R_o: a_0(src) == 1 - a_0(fu)
    # Action space is {0, 1}. Bitwise negation means 0 <-> 1.
    
    src_a0 = int(src.actions[0])
    fu_a0 = int(fu.actions[0])
    
    # Expected relation: sum == 1
    expected_sum = 1
    
    actual_sum = src_a0 + fu_a0
    
    # Score is the deviation from the expected symmetry.
    # For a correct agent, this should be 0 (or very close if actions are floats, but they are ints).
    return abs(actual_sum - expected_sum)
