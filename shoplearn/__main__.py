"""Command-line interface for shoplearn."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import NoReturn

from lab08_core import (
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn.checkpoint import (
    GAMMA,
    CheckpointError,
    init_training,
    load_checkpoint,
    make_params,
    q_table_sha256,
    save_checkpoint,
    train_steps,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


class CLIArgumentError(Exception):
    """Raised when command-line arguments are missing or invalid."""


class SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises CLIArgumentError instead of printing usage noise."""

    def error(self, message: str) -> NoReturn:
        raise CLIArgumentError(message)


def _fail(message: str) -> NoReturn:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def _parse_nonneg_int(raw: str, name: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise CLIArgumentError(f"{name} must be an integer, got {raw!r}") from exc
    if val < 0:
        raise CLIArgumentError(f"{name} must be >= 0, got {val}")
    return val


def _parse_pos_int(raw: str, name: str, minimum: int = 1) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise CLIArgumentError(f"{name} must be an integer, got {raw!r}") from exc
    if val < minimum:
        raise CLIArgumentError(f"{name} must be >= {minimum}, got {val}")
    return val


def _parse_alpha(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise CLIArgumentError(f"--alpha must be a number, got {raw!r}") from exc
    if not (0.0 < val <= 1.0) or math.isnan(val):
        raise CLIArgumentError(f"--alpha must be in (0, 1], got {raw!r}")
    return val


def _parse_half_life(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise CLIArgumentError(f"--half-life must be a number or inf, got {raw!r}") from exc
    if val <= 0.0 or math.isnan(val):
        raise CLIArgumentError(f"--half-life must be > 0 (or inf), got {raw!r}")
    return val


def _parse_epsilon(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise CLIArgumentError(f"--epsilon must be a number, got {raw!r}") from exc
    if not (0.0 <= val <= 1.0) or math.isnan(val):
        raise CLIArgumentError(f"--epsilon must be in [0, 1], got {raw!r}")
    return val


def _build_parser() -> SafeArgumentParser:
    parser = SafeArgumentParser(prog="shoplearn", add_help=True)
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train")
    train_p.add_argument("--fee", required=True)
    train_p.add_argument("--days", required=True)
    train_p.add_argument("--seed", required=True)
    train_p.add_argument("--out", required=True)
    train_p.add_argument("--resume", default=None)
    train_p.add_argument("--alpha", default=None)
    train_p.add_argument("--half-life", dest="half_life", default=None)
    train_p.add_argument("--epsilon", default=None)

    eval_p = sub.add_parser("evaluate")
    eval_p.add_argument("file")

    cmp_p = sub.add_parser("compare")
    cmp_p.add_argument("--fee", required=True)
    cmp_p.add_argument("--days", required=True)
    cmp_p.add_argument("--n-seeds", dest="n_seeds", required=True)

    return parser


def _cmd_train(args: argparse.Namespace) -> None:
    fee = _parse_nonneg_int(args.fee, "--fee")
    days = _parse_pos_int(args.days, "--days", minimum=1)
    seed = _parse_nonneg_int(args.seed, "--seed")
    out_path = Path(args.out)

    alpha_opt = _parse_alpha(args.alpha) if args.alpha is not None else None
    hl_opt = _parse_half_life(args.half_life) if args.half_life is not None else None
    eps_opt = _parse_epsilon(args.epsilon) if args.epsilon is not None else None

    if args.resume is not None:
        ts = load_checkpoint(Path(args.resume))
        if ts.fee != fee:
            raise CLIArgumentError(f"--fee ({fee}) does not match checkpoint ({ts.fee})")
        if ts.seed != seed:
            raise CLIArgumentError(f"--seed ({seed}) does not match checkpoint ({ts.seed})")
        if alpha_opt is not None and not math.isclose(ts.alpha, alpha_opt, rel_tol=0.0, abs_tol=1e-12):
            raise CLIArgumentError(f"--alpha ({alpha_opt}) does not match checkpoint ({ts.alpha})")
        if hl_opt is not None:
            both_inf = math.isinf(ts.half_life) and math.isinf(hl_opt)
            if not both_inf and not math.isclose(ts.half_life, hl_opt, rel_tol=0.0, abs_tol=1e-12):
                raise CLIArgumentError(
                    f"--half-life ({hl_opt}) does not match checkpoint ({ts.half_life})"
                )
        if eps_opt is not None and not math.isclose(ts.epsilon, eps_opt, rel_tol=0.0, abs_tol=1e-12):
            raise CLIArgumentError(f"--epsilon ({eps_opt}) does not match checkpoint ({ts.epsilon})")
    else:
        alpha = 0.5 if alpha_opt is None else alpha_opt
        half_life = 50.0 if hl_opt is None else hl_opt
        epsilon = 0.2 if eps_opt is None else eps_opt
        ts = init_training(fee=fee, seed=seed, alpha=alpha, half_life=half_life, epsilon=epsilon)

    train_steps(ts, days)
    save_checkpoint(ts, out_path)


def _cmd_evaluate(args: argparse.Namespace) -> None:
    ts = load_checkpoint(Path(args.file))
    params = make_params(ts.fee)
    mask = legal_mask(params)
    policy = greedy_policy(ts.q, mask, "greedy")
    score = score_policy(params, policy, GAMMA)
    vi = run_value_iteration(params, GAMMA, bellman_backup)
    optimum = vi.score
    regret = optimum - score
    orders = [int(val) for val in policy.probs.argmax(axis=1).tolist()]

    output = {
        "days_trained": ts.days_trained,
        "fee": ts.fee,
        "seed": ts.seed,
        "score": score,
        "optimum": optimum,
        "regret": regret,
        "policy": orders,
        "q_sha256": q_table_sha256(ts.q),
    }
    print(json.dumps(output))


def _cmd_compare(args: argparse.Namespace) -> None:
    fee = _parse_nonneg_int(args.fee, "--fee")
    days = _parse_pos_int(args.days, "--days", minimum=1)
    n_seeds = _parse_pos_int(args.n_seeds, "--n-seeds", minimum=2)

    params = make_params(fee)
    seeds = tuple(range(n_seeds))
    cmp = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=seeds,
    )
    output = {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": cmp.optimum,
        "routes": cmp.rows(),
    }
    print(json.dumps(output))


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "train":
            _cmd_train(args)
        elif args.command == "evaluate":
            _cmd_evaluate(args)
        elif args.command == "compare":
            _cmd_compare(args)
    except (CLIArgumentError, CheckpointError, ValueError) as exc:
        _fail(str(exc))


if __name__ == "__main__":
    main()
