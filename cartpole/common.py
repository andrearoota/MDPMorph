"""Shared helpers for the CartPole harness: paths, agent construction, deterministic rollouts."""

import os
import sys

import gymnasium as gym
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(REPO_ROOT, "cartpole", "data")
AGENT_DIR = os.path.join(DATA_DIR, "original_agent")
SUITE_DIR = os.path.join(DATA_DIR, "test_suites")
MUTANT_DIR = os.path.join(DATA_DIR, "mutants")

sys.path.append(os.path.join(REPO_ROOT, "cares_reinforcement_learning"))

from cares_reinforcement_learning.algorithm.policy import SACD  # noqa: E402
from cares_reinforcement_learning.networks.SACD import Actor, Critic  # noqa: E402
from cares_reinforcement_learning.util.configurations import SACDConfig  # noqa: E402

TASK = "CartPole-v1"
OBS_SIZE = 4
NUM_ACTIONS = 2
DEVICE = torch.device("cpu")  # small nets, batch 64: CPU is faster than MPS and deterministic


def make_agent(config: SACDConfig | None = None) -> SACD:
    config = config or SACDConfig()
    actor = Actor(OBS_SIZE, NUM_ACTIONS, config=config)
    critic = Critic(OBS_SIZE, NUM_ACTIONS, config=config)
    return SACD(actor_network=actor, critic_network=critic, config=config, device=DEVICE)


def make_actor() -> Actor:
    return Actor(OBS_SIZE, NUM_ACTIONS, config=SACDConfig())


def load_actor(path: str) -> Actor:
    actor = make_actor()
    actor.load_state_dict(torch.load(path, map_location=DEVICE))
    actor.eval()
    return actor


class MutantActor(torch.nn.Module):
    """SACD actor with the two structural faults the mutation operators need:
    `relu_off` (bool, hidden width) skips ReLU on those neurons in every hidden layer (AFRm),
    `extra` is a Linear layer inserted between the hidden stack and the discrete head (LAm)."""

    def __init__(self, base: Actor, relu_off: torch.Tensor | None = None, extra: torch.nn.Linear | None = None):
        super().__init__()
        self.base = base
        self.register_buffer("relu_off", relu_off if relu_off is not None else torch.zeros(0, dtype=torch.bool))
        self.extra = extra

    def forward(self, state):
        x = state
        for layer in self.base.act_net.model:
            if isinstance(layer, torch.nn.ReLU) and self.relu_off.numel() > 0:
                x = torch.where(self.relu_off, x, torch.relu(x))
            else:
                x = layer(x)
        if self.extra is not None:
            x = self.extra(x)
        action_probs = self.base.discrete_net(x)
        return None, (action_probs, None), torch.argmax(action_probs, dim=-1)


def save_mutant(path: str, actor: Actor, relu_off=None, extra=None, **meta) -> None:
    torch.save(
        {
            "actor": actor.state_dict(),
            "relu_off": relu_off,
            "extra": extra.state_dict() if extra is not None else None,
            **meta,
        },
        path,
    )


def load_mutant(path: str) -> MutantActor:
    blob = torch.load(path, map_location=DEVICE)
    base = make_actor()
    base.load_state_dict(blob["actor"])
    extra = None
    if blob["extra"] is not None:
        extra = torch.nn.Linear(*reversed(blob["extra"]["weight"].shape))
        extra.load_state_dict(blob["extra"])
    model = MutantActor(base, blob["relu_off"], extra)
    model.eval()
    return model


def batch_greedy(actor: torch.nn.Module, states: np.ndarray, chunk: int = 65536) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(states), chunk):
            _, (probs, _), _ = actor(torch.as_tensor(states[i : i + chunk], dtype=torch.float32))
            out.append(torch.argmax(probs, dim=-1).numpy())
    return np.concatenate(out)


def greedy_action(actor: torch.nn.Module, state: np.ndarray) -> int:
    with torch.no_grad():
        _, _, action = actor(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
    return int(action)


def make_env() -> gym.Env:
    return gym.make(TASK)


def rollout_from(env: gym.Env, actor: torch.nn.Module, init_state, max_steps: int = 500):
    """Run one noise-free deterministic episode from a given initial state.
    Returns (visited states incl. the initial one, episode return)."""
    env.reset(seed=0)
    env.unwrapped.state = np.array(init_state, dtype=np.float64)
    state = np.array(init_state, dtype=np.float32)
    states, ret = [state], 0.0
    for _ in range(max_steps):
        state, reward, terminated, truncated, _ = env.step(greedy_action(actor, state))
        ret += reward
        if terminated or truncated:
            break
        states.append(state)
    return states, ret


def read_suite(i: int) -> np.ndarray:
    return np.loadtxt(os.path.join(SUITE_DIR, f"T{i}.txt"), ndmin=2)
