"""MR2 (MDPMorph, local MDP, multi-step): from the same initial state, the reward accumulated
over the first I steps of the source exceeds that over the first J < I steps of the follow-up
by more than tau. Written as a violation score: the negated difference."""

NAME = "MR2"
I, J = 70, 10


def transform(s0, rng):
    return s0.copy()


def score(src, fu):
    return float(-(src.rewards[:I].sum() - fu.rewards[:J].sum()))
