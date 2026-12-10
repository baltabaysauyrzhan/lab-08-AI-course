"""Checkpoint serialization, validation, and deterministic Q-learning resume logic."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

FORMAT_VERSION = 1
GAMMA = 0.95


class CheckpointError(Exception):
    """Raised when a checkpoint file is missing, unreadable, damaged, or invalid."""


@dataclass
class TrainingState:
    """Complete mutable state required to pause and resume Q-learning identically."""

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    days_trained: int
    state: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator


def q_table_sha256(q: np.ndarray) -> str:
    """Compute SHA-256 hex digest of contiguous float64 Q-table."""
    arr = np.ascontiguousarray(q, dtype="<f8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def make_params(fee: int) -> ShopParams:
    """Create ShopParams with the given delivery fee."""
    return ShopParams(order_fixed_cost=fee)


def init_training(
    fee: int,
    seed: int,
    alpha: float,
    half_life: float,
    epsilon: float,
) -> TrainingState:
    """Initialize a fresh Q-learning session matching run_q_learning exactly."""
    params = make_params(fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape, dtype=np.float64)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape, dtype=np.float64)
    state, _ = env.reset(seed=env_seed)
    return TrainingState(
        fee=fee,
        seed=seed,
        alpha=alpha,
        half_life=half_life,
        epsilon=epsilon,
        days_trained=0,
        state=int(state),
        q=q,
        visits=visits,
        env=env,
        agent_rng=agent_rng,
    )


def train_steps(ts: TrainingState, days: int) -> None:
    """Advance Q-learning by ``days`` steps in place without replaying earlier days."""
    mask = legal_mask(ts.env.params)
    for _ in range(days):
        action = int(epsilon_greedy(ts.q, ts.state, ts.epsilon, mask, ts.agent_rng))
        next_state, reward, terminated, truncated, _ = ts.env.step(action)
        step_size = ts.alpha / (1.0 + ts.visits[ts.state, action] / ts.half_life)
        ts.visits[ts.state, action] += 1.0
        q_update(
            ts.q,
            ts.state,
            action,
            reward,
            next_state,
            step_size,
            GAMMA,
            mask,
        )
        ts.state = int(next_state)
        ts.days_trained += 1
        if terminated or truncated:
            next_obs, _ = ts.env.reset()
            ts.state = int(next_obs)


def _encode_q(q: np.ndarray) -> list[list[float | None]]:
    """Encode Q-table with -inf represented as None for strict JSON."""
    rows: list[list[float | None]] = []
    for row in q:
        rows.append([None if np.isneginf(val) else float(val) for val in row])
    return rows


def _decode_q(raw_q: Any, mask: np.ndarray) -> np.ndarray:
    """Decode and validate Q-table against the legal action mask."""
    if not isinstance(raw_q, list) or len(raw_q) != mask.shape[0]:
        raise CheckpointError("damaged checkpoint: invalid Q-table shape")
    q = np.empty(mask.shape, dtype=np.float64)
    for s in range(mask.shape[0]):
        row = raw_q[s]
        if not isinstance(row, list) or len(row) != mask.shape[1]:
            raise CheckpointError("damaged checkpoint: invalid Q-table row")
        for a in range(mask.shape[1]):
            val = row[a]
            if not mask[s, a]:
                if val is not None:
                    raise CheckpointError("damaged checkpoint: illegal action is not null")
                q[s, a] = -np.inf
            else:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise CheckpointError("damaged checkpoint: non-finite legal Q value")
                q[s, a] = float(val)
    return q


def _decode_visits(raw_visits: Any, mask: np.ndarray) -> np.ndarray:
    """Decode and validate visit counts array."""
    if not isinstance(raw_visits, list) or len(raw_visits) != mask.shape[0]:
        raise CheckpointError("damaged checkpoint: invalid visits table shape")
    visits = np.zeros(mask.shape, dtype=np.float64)
    for s in range(mask.shape[0]):
        row = raw_visits[s]
        if not isinstance(row, list) or len(row) != mask.shape[1]:
            raise CheckpointError("damaged checkpoint: invalid visits table row")
        for a in range(mask.shape[1]):
            val = row[a]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) < 0 or not math.isfinite(float(val)):
                raise CheckpointError("damaged checkpoint: invalid visit count")
            visits[s, a] = float(val)
    return visits


def save_checkpoint(ts: TrainingState, out_path: Path) -> None:
    """Write checkpoint atomically to ``out_path``."""
    payload = {
        "format_version": FORMAT_VERSION,
        "fee": ts.fee,
        "seed": ts.seed,
        "alpha": ts.alpha,
        "half_life": None if math.isinf(ts.half_life) else ts.half_life,
        "epsilon": ts.epsilon,
        "days_trained": ts.days_trained,
        "state": ts.state,
        "q": _encode_q(ts.q),
        "visits": ts.visits.tolist(),
        "env_state": ts.env.get_state(),
        "agent_rng_state": ts.agent_rng.bit_generator.state,
    }
    text = json.dumps(payload, indent=2, allow_nan=False)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(out_path)
    except OSError as exc:
        raise CheckpointError(f"cannot write checkpoint to {out_path}: {exc}") from exc


def load_checkpoint(path: Path) -> TrainingState:
    """Load and strictly validate a checkpoint file."""
    if not path.exists() or not path.is_file():
        raise CheckpointError(f"checkpoint file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"damaged or unreadable checkpoint file: {path}") from exc

    if not isinstance(data, dict):
        raise CheckpointError("damaged checkpoint: root must be a JSON object")

    required_keys = {
        "format_version",
        "fee",
        "seed",
        "alpha",
        "half_life",
        "epsilon",
        "days_trained",
        "state",
        "q",
        "visits",
        "env_state",
        "agent_rng_state",
    }
    if not required_keys.issubset(data.keys()):
        raise CheckpointError("damaged checkpoint: missing required fields")

    if data["format_version"] != FORMAT_VERSION or isinstance(data["format_version"], bool):
        raise CheckpointError(f"unsupported checkpoint format version: {data['format_version']!r}")

    fee = data["fee"]
    seed = data["seed"]
    days_trained = data["days_trained"]
    state = data["state"]
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (fee, seed, days_trained, state)):
        raise CheckpointError("damaged checkpoint: invalid integer metadata")
    if fee < 0 or seed < 0 or days_trained < 1:
        raise CheckpointError("damaged checkpoint: metadata values out of range")

    alpha = data["alpha"]
    epsilon = data["epsilon"]
    raw_hl = data["half_life"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) <= 1.0):
        raise CheckpointError("damaged checkpoint: invalid alpha")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not (0.0 <= float(epsilon) <= 1.0):
        raise CheckpointError("damaged checkpoint: invalid epsilon")
    if raw_hl is None:
        half_life = float("inf")
    elif not isinstance(raw_hl, bool) and isinstance(raw_hl, (int, float)) and float(raw_hl) > 0.0 and math.isfinite(float(raw_hl)):
        half_life = float(raw_hl)
    else:
        raise CheckpointError("damaged checkpoint: invalid half_life")

    params = make_params(fee)
    if not (0 <= state <= params.capacity):
        raise CheckpointError("damaged checkpoint: state out of bounds")

    mask = legal_mask(params)
    q = _decode_q(data["q"], mask)
    visits = _decode_visits(data["visits"], mask)

    env_state = data["env_state"]
    if not isinstance(env_state, dict):
        raise CheckpointError("damaged checkpoint: invalid env_state")
    env = InventoryEnv(params)
    try:
        env.set_state(env_state)
    except ValueError as exc:
        raise CheckpointError("damaged checkpoint: corrupted environment state") from exc

    if env_state.get("stock") != state:
        raise CheckpointError("damaged checkpoint: environment stock disagrees with saved state")

    rng_state = data["agent_rng_state"]
    if not isinstance(rng_state, dict):
        raise CheckpointError("damaged checkpoint: invalid agent RNG state")
    try:
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = rng_state
    except (TypeError, ValueError, KeyError) as exc:
        raise CheckpointError("damaged checkpoint: corrupted agent RNG state") from exc

    return TrainingState(
        fee=fee,
        seed=seed,
        alpha=float(alpha),
        half_life=half_life,
        epsilon=float(epsilon),
        days_trained=days_trained,
        state=state,
        q=q,
        visits=visits,
        env=env,
        agent_rng=agent_rng,
    )
