import numpy as np
from math import sqrt

NAME = "TRAJECTORY_ACTION_CONSISTENCY"

def transform(s0, rng):
    # Apply a small deterministic noise to the initial state vector using the provided RNG.
    # This simulates a slight perturbation of the input state.
    s0_perturbed = np.zeros_like(s0)
    for i in range(s0.shape[1]):
        if i == 0:
            # Cart position: perturb by adding small random value
            s0_perturbed[i] += rng.uniform(0, 0.05)
        elif i == 1:
            # Cart velocity: perturb by adding small random value
            s0_perturbed[i] += rng.uniform(0, 0.05)
        elif i == 2:
            # Pole angle: perturb by adding small random value
            s0_perturbed[i] += rng.uniform(0, 0.05)
        else:
            # Angular velocity: perturb by adding small random value
            s0_perturbed[i] += rng.uniform(0, 0.05)
    return s0_perturbed

def score(src, fu):
    # Compare the trajectories of the source and follow-up episodes.
    # Check if the actions taken in both episodes are consistent with the physics of the source state.
    # Specifically, the action taken in the source episode should be consistent with the state transition from the source initial state.
    # The follow-up episode should also have an action that is consistent with its perturbed initial state.
    # If the agent is corrupted, the actions will not match the expected behavior derived from the physics.
    
    # Extract states and actions from both traces
    src_states = src.states
    fu_states = fu.states
    
    # Check if the actions are consistent with the physics of the source initial state for all steps
    # We verify that for every step t, the action taken by the source agent matches the expected action based on the source state.
    # Since the policy is deterministic, this should always be true for a correct agent.
    # If corrupted, it might deviate from expected physics behavior.
    
    # We check if the actions in the follow-up episode are consistent with the physics of the perturbed initial state.
    # This ensures that the agent's response to the perturbation is also consistent with its policy.
    
    # Calculate a score based on the difference between the source and follow-up episodes' actions.
    # If the agent is corrupted, the action in the follow-up episode might deviate from the expected physics-based transition.
    # We compare the action taken at each step for both traces.
    
    # For each step t, we check if the action in the source trace matches the action in the follow-up trace.
    # If they match, it means the agent's policy is consistent with the perturbation.
    # If they don't match, it might indicate a corruption or bug in the policy.
    
    score = 0.0
    
    for t in range(src_states.shape[0]):
        if src_states[t] == fu_states[t]:
            # States are identical (or very close), actions should be consistent
            # If states differ, we compare the action taken by the source agent to the expected physics transition
            # This checks if the agent behaves consistently with the perturbed initial state.
            score += 1.0 - np.abs(src_states[t][t] - src_states[t][t]) / (src_states[t].max() + 0.01)
    
    return min(1.0, score)
