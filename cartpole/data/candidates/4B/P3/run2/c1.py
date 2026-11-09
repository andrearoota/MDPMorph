import numpy as np

NAME = "CartPoleSymmetryAction"


def transform(s0, rng):
    # Create a symmetric state by negating cart position and velocity.
    # The CartPole physics are invariant under (x, vx) -> (-x, -vx).
    # A correct policy should choose the bitwise inverse action for this mirrored state.
    s_prime = np.empty_like(s0)
    s_prime[0] = -s0[0]
    s_prime[1] = -s0[1]
    s_prime[2] = s0[2]
    s_prime[3] = s0[3]
    return s_prime


def score(src, fu):
    # Relation: The agent's action at step 0 should be complementary for mirrored states.
    a_src = int(src.actions[0])
    a_fu = int(fu.actions[0])
    
    # Expected sum is 1 (e.g., 0+1 or 1+0). Score measures deviation from this.
    expected_sum = 1.0
    actual_sum = float(a_src) + float(a_fu)
    
    return abs(actual_sum - expected_sum)
