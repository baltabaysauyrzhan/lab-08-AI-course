"""Core RL update and action-selection functions from Lab 07."""

from __future__ import annotations

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]."""
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Return a random legal order with probability epsilon, else the greedy legal order."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    masked_q = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(masked_q))


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Update q[state, action] in place with one Q-learning step."""
    next_best = float(np.max(np.where(mask[next_state], q[next_state], -np.inf)))
    target = reward + gamma * next_best
    q[state, action] += alpha * (target - q[state, action])
