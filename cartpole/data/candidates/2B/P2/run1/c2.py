import numpy as np
import math

NAME = "Robustness to Initial State Perturbations"


def transform(s0, rng):
    # Generate a perturbed initial state using random noise
    # This tests if the agent's behavior is stable under small perturbations in initial conditions.
    # Since s0 and s0' are generated via rng, they are different.
    # The agent should produce similar action sequences for these perturbed inputs.
    noise = np.random.uniform(-0.01, 0.01, (4,))
    return s0 + noise


def score(src, fu):
    # Calculate how different the traces are based on actions.
    # A good agent should produce similar action sequences for perturbed initial states.
    # Therefore, a lower score indicates better robustness (less divergence).
    
    # Check if both traces have the same number of steps
    length = len(src.states[0])
    
    diff_steps = 0
    
    # We iterate over the steps to compare actions
    for i in range(length):
        src_action = src.actions[i]
        fu_action = fu.actions[i]
        
        # If actions differ significantly, it indicates a potential policy deviation or fault.
        # Since we want low score for correct agent (robust), we count differences.
        if not np.array_equal(src_action, fu_action):
            diff_steps += 1
            
    return float(diff_steps) / length
