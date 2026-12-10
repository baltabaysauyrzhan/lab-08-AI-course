# Lab 08: The learner that remembers, and the repository that proves it

shoplearn is a reinforcement learning CLI and checkpointing package for the inventory shop MDP in lab08_core.py. It persists Q-learning progress across runs so training can be paused and resumed deterministically.

## Installation

Create a Python 3.12 virtual environment and install pinned dependencies:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## CLI Usage

### 1. Train and save a checkpoint

    python -m shoplearn train --fee 150 --days 2000 --seed 1 --out ckpt.json

### 2. Resume training from a checkpoint

    python -m shoplearn train --fee 150 --days 3000 --seed 1 --resume ckpt.json --out ckpt_5000.json

### 3. Evaluate a saved checkpoint

    python -m shoplearn evaluate ckpt_5000.json

### 4. Compare strategies

    python -m shoplearn compare --fee 150 --days 5000 --n-seeds 5

## Testing

    pytest -v
