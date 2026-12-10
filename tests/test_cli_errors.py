"""Tests for CLI error handling, corrupted/missing checkpoints, and evaluate/compare JSON."""

import json
import subprocess
import sys
from pathlib import Path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        capture_output=True,
        text=True,
    )


def test_missing_checkpoint_exits_cleanly_without_traceback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    res = _run_cli("evaluate", str(missing))
    assert res.returncode != 0
    assert "Traceback" not in res.stderr
    assert res.stderr.strip() != ""


def test_truncated_checkpoint_exits_cleanly(tmp_path: Path) -> None:
    ckpt = tmp_path / "train.json"
    ok = _run_cli("train", "--fee", "150", "--days", "50", "--seed", "3", "--out", str(ckpt))
    assert ok.returncode == 0
    raw = ckpt.read_text(encoding="utf-8")
    ckpt.write_text(raw[: len(raw) // 2], encoding="utf-8")

    res = _run_cli("train", "--fee", "150", "--days", "50", "--seed", "3", "--resume", str(ckpt), "--out", str(ckpt))
    assert res.returncode != 0
    assert "Traceback" not in res.stderr


def test_mismatched_resume_params_fail_cleanly(tmp_path: Path) -> None:
    ckpt = tmp_path / "train.json"
    ok = _run_cli("train", "--fee", "150", "--days", "40", "--seed", "5", "--out", str(ckpt))
    assert ok.returncode == 0

    res = _run_cli("train", "--fee", "0", "--days", "40", "--seed", "5", "--resume", str(ckpt), "--out", str(ckpt))
    assert res.returncode != 0
    assert "Traceback" not in res.stderr


def test_invalid_cli_flags_fail_cleanly(tmp_path: Path) -> None:
    res = _run_cli("train", "--fee", "150", "--days", "-10", "--seed", "1", "--out", str(tmp_path / "x.json"))
    assert res.returncode != 0
    assert "Traceback" not in res.stderr


def test_compare_outputs_valid_json() -> None:
    res = _run_cli("compare", "--fee", "150", "--days", "100", "--n-seeds", "2")
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["fee"] == 150
    assert payload["days"] == 100
    assert payload["n_seeds"] == 2
    assert len(payload["routes"]) == 3
