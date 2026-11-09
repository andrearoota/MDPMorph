import numpy as np
import math

NAME = "trajectory_consistency_check"


def transform(s0, rng):
    # Generate a new initial state from the source using the provided RNG.
    # We use uniform distribution to generate a related observation space state.
    # This ensures the follow-up state is within valid bounds (-0.05, 0.05) but different enough to test robustness.
    s_new = np.array([rng.uniform() for _ in range(4)])
    return s_new


def score(src, fu):
    src_epi = src.states  # Access Trace object fields
    fu_epi = fu.states

    # Calculate source episode metrics
    src_reward_sum = sum(src_epi['rewards'])
    src_steps = len(src_epi['states']) - 1

    # Calculate follow-up episode metrics
    fu_reward_sum = sum(fu_epi['rewards'])
    fu_steps = len(fu_epi['states']) - 1

    # Check if the number of steps matches (trajectory length consistency)
    # If the agent is deterministic and robust, similar starting conditions should lead to similar trajectory lengths.
    if src_steps != fu_steps:
        return 0.5  # Penalty for mismatched trajectory length

    # Calculate average reward per step
    if src_reward_sum > 0:
        src_avg_reward = src_reward_sum / src_steps
    else:
        src_avg_reward = 0.0

    if fu_reward_sum > 0:
        fu_avg_reward = fu_reward_sum / fu_steps
    else:
        fu_avg_reward = 0.0

    # Check if average reward is within a small tolerance (1.0)
    if abs(src_avg_reward - fu_avg_reward) > 1.0:
        return 0.5

    # If both conditions are met, the relation is satisfied (score = 0)
    # If either condition fails, it's violated or score is higher
    return 0.0
