"""Tests for exact bit-for-bit checkpointing and training resumption."""

import json
import subprocess
import sys
from pathlib import Path

from lab08_core import greedy_policy, legal_mask, run_q_learning, score_policy
from shoplearn.checkpoint import GAMMA, init_training, q_table_sha256, train_steps
from shoplearn.learners import epsilon_greedy, q_update


def test_q_learning_matches_reference_run() -> None:
    sample_ts = init_training(fee=150, seed=42, alpha=0.5, half_life=50.0, epsilon=0.2)
    ref = run_q_learning(
        sample_ts.env.params,
        GAMMA,
        n_steps=250,
        seed=42,
        choose_action=epsilon_greedy,
        update=q_update,
    )
    ts = init_training(fee=150, seed=42, alpha=0.5, half_life=50.0, epsilon=0.2)
    train_steps(ts, 250)
    got_score = score_policy(ts.env.params, greedy_policy(ts.q, legal_mask(ts.env.params)), GAMMA)
    assert got_score == ref.score


def test_split_training_matches_single_run_bit_for_bit(tmp_path: Path) -> None:
    ckpt_a = tmp_path / "ckpt_a.json"
    ckpt_ab_split = tmp_path / "ckpt_ab_split.json"
    ckpt_ab_direct = tmp_path / "ckpt_ab_direct.json"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "shoplearn",
            "train",
            "--fee",
            "150",
            "--days",
            "120",
            "--seed",
            "7",
            "--out",
            str(ckpt_a),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "shoplearn",
            "train",
            "--fee",
            "150",
            "--days",
            "180",
            "--seed",
            "7",
            "--resume",
            str(ckpt_a),
            "--out",
            str(ckpt_ab_split),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "shoplearn",
            "train",
            "--fee",
            "150",
            "--days",
            "300",
            "--seed",
            "7",
            "--out",
            str(ckpt_ab_direct),
        ],
        check=True,
    )

    eval_split = subprocess.run(
        [sys.executable, "-m", "shoplearn", "evaluate", str(ckpt_ab_split)],
        check=True,
        capture_output=True,
        text=True,
    )
    eval_direct = subprocess.run(
        [sys.executable, "-m", "shoplearn", "evaluate", str(ckpt_ab_direct)],
        check=True,
        capture_output=True,
        text=True,
    )

    data_split = json.loads(eval_split.stdout)
    data_direct = json.loads(eval_direct.stdout)

    assert data_split["days_trained"] == 300
    assert data_split["q_sha256"] == data_direct["q_sha256"]
    assert data_split["policy"] == data_direct["policy"]
    assert data_split["score"] == data_direct["score"]
    assert q_table_sha256(init_training(150, 7, 0.5, 50.0, 0.2).q) != data_direct["q_sha256"]
