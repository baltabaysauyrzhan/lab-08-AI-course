# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| `fee`, `seed`, `alpha`, `half_life`, `epsilon` | Saved in the checkpoint | Guarantees resumed runs stay on the same shop, hyperparameters, and seed stream |
| `days_trained` | Saved in the checkpoint | Tracks total environment days trained across sessions |
| `state` (current shelf stock) | Saved in the checkpoint | Needed so the next step continues from the exact shelf stock |
| `q` (action-value table) | Saved in the checkpoint (`-inf` stored as `null`) | Holds learned value estimates across all stock and order pairs |
| `visits` (pair update counts) | Saved in the checkpoint | Preserves exact decaying step-size schedule `alpha / (1 + n / half_life)` |
| `env_state` (`stock`, `day`, `rng` bit generator state) | Saved in the checkpoint | Continues the exact demand stream without resetting or replaying past days |
| `agent_rng_state` (exploration RNG state) | Saved in the checkpoint | Preserves exact epsilon-greedy random choices across pause/resume boundaries |
| `ShopParams`, `demand_cdf`, legal action mask, and value iteration optimum | Recomputed | Deterministic functions of `fee` and the discount factor |

Saving only `fee`, `seed`, and total days to replay everything from scratch would cost extra environment steps and RNG draws on every continuation, slowing long multi-stage runs down. Worse, if `days` passed to `--resume` represents additional days rather than cumulative days—or if parameters change—replaying from the start can either duplicate updates or diverge from the intended schedule.

## 2. Tools and storage

- **Checkpoint format**: JSON with explicit `-inf` to `null` encoding for illegal shelf actions and atomic write via temporary file replacement. Considered Python `pickle`, which is less transparent to inspect and unsafe with untrusted or corrupted files.
- **Command line library**: Standard-library `argparse` wrapped with a custom error handler that formats invalid flags cleanly without stack traces. Considered `click`, which adds an external dependency not needed for three subcommands.
- **Test tool**: `pytest` with `subprocess` CLI integration tests. Considered `unittest`, while `pytest` gives concise assertions, `tmp_path` fixtures, and standard CI ergonomics.
- **Dependency pinning**: Exact versions in `requirements.txt` (`numpy==2.1.3`, `pytest==8.3.4`, `-e .`) paired with `pyproject.toml`. Considered loose version ranges (`>=`), which risk silent numerical or behavior drift across environments.
- **CI**: GitHub Actions workflow on `ubuntu-latest` with Python 3.12 running `pytest -v` on pushes and pull requests. Considered manual local testing only, which would not verify clean-environment execution automatically.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint path on `evaluate` or `--resume` | Prints a short error message to `stderr` without a traceback and exits with non-zero status | `tests/test_cli_errors.py::test_missing_checkpoint_exits_cleanly_without_traceback` |
| Truncated or invalid JSON checkpoint | Rejects during parsing/validation, prints error to `stderr` without traceback, exits with non-zero status | `tests/test_cli_errors.py::test_truncated_checkpoint_exits_cleanly` |
| Mismatched `--fee` (or other training parameters) on `--resume` | Detects mismatch against checkpoint metadata, prints error to `stderr`, exits with non-zero status | `tests/test_cli_errors.py::test_mismatched_resume_params_fail_cleanly` |
| Invalid CLI argument values (such as `--days -10`) | Rejects argument before training/evaluation, prints error to `stderr` without traceback, exits with non-zero status | `tests/test_cli_errors.py::test_invalid_cli_flags_fail_cleanly` |

One failure the program does **not** handle is a mid-process power loss or `SIGKILL` occurring *while* replacing the output file or if a user manually edits a checkpoint so `visits` is zeroed while `q` already reflects many updates. Handling power-loss resilience cleanly would require write-ahead logging or checksummed commit records with recovery checks on load.

## 4. AI-use declaration

I used Gemini to understand the lab requirements, break down the tasks, and generate initial drafts for the package modules (`shoplearn/learners.py`, `shoplearn/checkpoint.py`, `shoplearn/__main__.py`), tests, CI workflow, `README.md`, and `DESIGN.md`. I set up the environment, ran and debugged the commands and `pytest -v` locally, edited `DESIGN.md` directly on GitHub, and reviewed and pushed the changes to the repository myself.
