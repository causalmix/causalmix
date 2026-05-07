"""Shared paths and dispatch helpers for figure scripts."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = REPO_ROOT / "scripts"
OUTPUT_ROOT = REPO_ROOT / "outputs"
FIGURE_OUTPUT_ROOT = OUTPUT_ROOT / "figures"
PAPER_FIGURE_ROOT = REPO_ROOT / "paper_figures"


def ensure_matplotlib_cache() -> None:
    """Keep matplotlib cache writes out of the repo and user home."""
    if os.environ.get("MPLCONFIGDIR"):
        return
    cache_dir = Path("/tmp") / f"matplotlib_{os.getuid()}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache_dir)


def run_script(script_name: str, args: Sequence[str]) -> int:
    """Run an existing script as if it had been invoked directly."""
    script_path = SCRIPT_ROOT / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Unknown script: {script_path}")

    ensure_matplotlib_cache()
    old_argv = sys.argv[:]
    old_path = sys.path[:]
    try:
        sys.argv = [str(script_path), *args]
        for path in (str(SCRIPT_ROOT), str(REPO_ROOT)):
            if path not in sys.path:
                sys.path.insert(0, path)
        runpy.run_path(str(script_path), run_name="__main__")
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        raise
    finally:
        sys.argv = old_argv
        sys.path = old_path
    return 0

