import numpy as np

NAME = "cart_pole_action_symmetry"


def transform(s0, rng):
    # Create a symmetric follow-up state by negating cart position and velocity
    # This exploits the physical symmetry of CartPole around the equilibrium
    s0_sym = np.array([-s0[0], -s0[1], s0[2], s0[3]])
    return s0_sym


def score(src, fu):
    # Check action symmetry at step 0 for upright pole states
    # For symmetric initial conditions (negated cart pos/vel), 
    # actions should be complementary for a correctly trained agent
    if len(src.actions) > 0 and len(fu.actions) > 0:
        # Only check when pole is upright in both episodes
        if abs(src.states[0, 2]) < 0.15 and abs(fu.states[0, 2]) < 0.15:
            # Check that cart states are approximately symmetric (within noise tolerance)
            cart_pos_sum = abs(src.states[0, 0] + fu.states[0, 0])
            cart_vel_sum = abs(src.states[0, 1] + fu.states[0, 1])
            
            if cart_pos_sum < 0.15 and cart_vel_sum < 0.15:
                # States are approximately symmetric; actions should be complementary
                if src.actions[0] == fu.actions[0]:
                    return 1.0
    
    return 0.0
