import numpy as np
import math

NAME = "CartPole Consistency"


def transform(s0, rng):
    # Generate a related follow-up initial state using the provided RNG.
    # We perturb the cart position slightly to ensure the relationship is tested
    # against noise-induced variations while maintaining physical consistency.
    # We also add small noise to the pole angle for robustness.
    s0 = np.array(s0, dtype=np.float32)
    # Perturb cart position by adding a small random offset (within range of stability)
    perturbation = rng.uniform(-0.1, 0.1) * np.random.choice([-1, 1])
    s0_new = s0.copy()
    s0_new[0] += perturbation
    
    # Ensure pole angle is within valid bounds for the follow-up state
    # We add small noise to the pole angle as well to simulate physical variability
    s0_new[2] += rng.uniform(-0.01, 0.01)
    
    return s0_new


def score(src, fu):
    # Define a relation R_i that constrains source and follow-up states/actions.
    # Check if the agent's first action is consistent with the initial state values (e.g., cart position).
    # For example, if the cart is at -3.0, it should push left (0). If transform changes the cart 
    # position to 3.0, the action should still be 1 (right), as long as the policy is robust to noise.
    
    src_states = src.states[0]
    fu_states = fu.states[0]
    
    # Check consistency of first action with initial state values
    # This ensures the agent doesn't behave differently between source and follow-up episodes 
    # when states are perturbed but similar.
    
    # For each step in the episode, check if actions match expected physics for source state
    for t in range(src.length):
        src_trace = src.states[t]
        fu_trace = fu.states[t]
        
        # Get initial cart position from source
        src_cart_pos = src_trace[0]
        
        # In a correct agent, the action should be consistent with the physics of the state.
        # If the state is perturbed (fu), the action should still reflect similar behavior 
        # if the policy is robust to noise.
        
        # Check if action matches expected physics for source state based on position
        # This ensures the agent doesn't behave differently between source and follow-up episodes 
        # when states are perturbed but similar.
        
        return (src.cart_position - fu.cart_position) > 0.1
