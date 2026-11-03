"""Batched CartPole-v1 (gymnasium 0.29) with bounded transition noise.

Steps N episodes at once with one actor forward pass per step. The dynamics, constants,
termination and 500-step truncation are copied from gymnasium's CartPoleEnv.step (Euler
integrator, float64 internal state, float32 observations, reward 1 on every step including
the terminating one). With eps = 0 it reproduces gymnasium exactly (tests/test_vec_env.py).

Noise (MDPMorph Assumption 3): after each transition the internal state gets U(-eps, eps)
per dimension, before the termination check. Each episode draws its noise from its own
generator, seeded from (suite, case, role), so a source run and its follow-up get different
noise streams while every agent sees the same streams.
"""

import math
from dataclasses import dataclass

import numpy as np

from common import batch_greedy

GRAVITY, MASSCART, MASSPOLE = 9.8, 1.0, 0.1
TOTAL_MASS = MASSPOLE + MASSCART
LENGTH = 0.5
POLEMASS_LENGTH = MASSPOLE * LENGTH
FORCE_MAG, TAU = 10.0, 0.02
THETA_THRESHOLD = 12 * 2 * np.pi / 360
X_THRESHOLD = 2.4
MAX_STEPS = 500

ROLES = {"source": 0, "followup": 1}


@dataclass
class Trace:
    """One episode. states has T+1 rows (s_0 .. s_T); actions and rewards have T rows."""

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray

    @property
    def length(self) -> int:
        return len(self.actions)


@dataclass
class Batch:
    states: np.ndarray  # (N, MAX_STEPS + 1, 4) float32, rows past lengths[i] are zero
    actions: np.ndarray  # (N, MAX_STEPS) int8
    lengths: np.ndarray  # (N,) int

    def __len__(self):
        return len(self.lengths)

    def trace(self, i: int) -> Trace:
        t = int(self.lengths[i])
        return Trace(self.states[i, : t + 1], self.actions[i, :t], np.ones(t, dtype=np.float32))


def noise_seed(base: int, suite: int, case: int, role: str) -> np.random.SeedSequence:
    return np.random.SeedSequence([base, suite, case, ROLES[role]])


def step_dynamics(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Vectorised CartPoleEnv.step physics on a float64 (n, 4) state."""
    x, x_dot, theta, theta_dot = state.T
    force = np.where(action == 1, FORCE_MAG, -FORCE_MAG)
    # gymnasium works on Python floats: math.cos/sin (numpy's differ in the last ulp) and
    # costheta**2 through C pow() (numpy squares as x*x), so mirror both to stay bit-exact
    cos_list = [math.cos(t) for t in theta]
    costheta = np.array(cos_list)
    cos2 = np.array([c**2 for c in cos_list])
    sintheta = np.fromiter(map(math.sin, theta), dtype=np.float64, count=len(theta))
    temp = (force + POLEMASS_LENGTH * theta_dot**2 * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (4.0 / 3.0 - MASSPOLE * cos2 / TOTAL_MASS))
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    return np.stack(
        [x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc], axis=1
    )


def terminated(state: np.ndarray) -> np.ndarray:
    return (np.abs(state[:, 0]) > X_THRESHOLD) | (np.abs(state[:, 2]) > THETA_THRESHOLD)


def simulate(actor, inits: np.ndarray, eps: float = 0.0, seeds=None, max_steps: int = MAX_STEPS) -> Batch:
    """Deterministic greedy episodes of `actor` from each initial state in `inits` (N, 4)."""
    n = len(inits)
    noise = None
    if eps > 0:
        noise = np.stack([np.random.default_rng(s).uniform(-eps, eps, size=(max_steps, 4)) for s in seeds])

    state = np.array(inits, dtype=np.float64)
    states = np.zeros((n, max_steps + 1, 4), dtype=np.float32)
    actions = np.zeros((n, max_steps), dtype=np.int8)
    lengths = np.full(n, max_steps)
    states[:, 0] = state
    alive = np.ones(n, dtype=bool)
    for t in range(max_steps):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        act = batch_greedy(actor, states[idx, t])
        actions[idx, t] = act
        nxt = step_dynamics(state[idx], act)
        if noise is not None:
            nxt += noise[idx, t]
        state[idx] = nxt
        states[idx, t + 1] = nxt
        done = terminated(nxt)
        lengths[idx[done]] = t + 1
        alive[idx[done]] = False
    return Batch(states, actions, lengths)
