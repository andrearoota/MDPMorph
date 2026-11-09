import numpy as np

NAME = "cartpole_metamorphic"


def transform(s0, rng):
    # Add small noise to observations using the provided rng for perturbation
    s0_perturbed = s0.copy()
    for i in range(4):
        s0_perturbed[i] += rng.uniform(-1e-6, 1e-6)
    return s0_perturbed


def score(src, fu):
    # Check if the trace satisfies termination conditions in both runs.
    # Violation occurs if pole angle > 12 degrees (approx 0.2095 rad) in either run.
    violation_score = 0
    
    def check_constraint(trace):
        states = trace.states
        actions = trace.actions
        
        # Check termination condition for pole angle > 0.2095 rad
        # If any state violates bounds, score increases
        for i in range(len(states)):
            val = states[i]
            # Pole angle should be within [-0.2095, 0.2095]
            if not (val >= -0.2095 and val <= 0.2095):
                return True
        
        return False
    
    # Check if any constraint is violated in either run
    for src_trace, fu_trace in [(src, fu), (fu, src)]:
        if check_constraint(src_trace):
            violation_score += 1
            
    return float(violation_score)
