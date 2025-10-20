# src/rna_recycling/tasks.py
# Lightweight task runners exposed via [project.scripts] so you can do:
#   uv run lint
#   uv run fmt
#   uv run fmt-check
#   uv run test
#   uv run precommit
#
# Behavior:
# - With no extra args, each task runs a sensible default (e.g., ruff check src tests).
# - If you pass extra args (e.g., `uv run lint -- --fix src`), they override defaults
#   and are forwarded directly to the underlying tool (ruff/black/pytest/pre-commit).

from __future__ import annotations

import sys
import subprocess
from typing import List


def _run(cmd: List[str]) -> int:
    """Run a subprocess, streaming output; return the exit code."""
    try:
        return subprocess.call(cmd)
    except FileNotFoundError:
        print(f"[tasks] Command not found: {cmd[0]}", file=sys.stderr)
        return 127


def lint() -> None:
    """Run ruff. Defaults to: `ruff check src tests`."""
    extra = sys.argv[1:]
    if extra:
        code = _run(["ruff"] + extra)
    else:
        code = _run(["ruff", "check", "src", "tests"])
    sys.exit(code)


def fmt() -> None:
    """Run black. Defaults to: `black src tests`."""
    extra = sys.argv[1:]
    if extra:
        code = _run(["black"] + extra)
    else:
        code = _run(["black", "src", "tests"])
    sys.exit(code)


def fmt_check() -> None:
    """Run black in check mode. Defaults to: `black --check src tests`."""
    extra = sys.argv[1:]
    if extra:
        # Allow full override, e.g., `uv run fmt-check -- src --diff`
        code = _run(["black"] + extra)
    else:
        code = _run(["black", "--check", "src", "tests"])
    sys.exit(code)


def test() -> None:
    """Run pytest. Defaults to: `pytest -q`."""
    extra = sys.argv[1:]
    if extra:
        code = _run(["pytest"] + extra)
    else:
        code = _run(["pytest", "-q"])
    sys.exit(code)


def precommit() -> None:
    """Run pre-commit. Defaults to: `pre-commit run --all-files`."""
    extra = sys.argv[1:]
    if extra:
        code = _run(["pre-commit"] + extra)
    else:
        code = _run(["pre-commit", "run", "--all-files"])
    sys.exit(code)
