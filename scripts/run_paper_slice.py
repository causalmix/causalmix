#!/usr/bin/env python3
"""Compatibility wrapper for the older paper_slices workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_builder.runner import load_runner


RUN_NOTES = REPO_ROOT / "run_notes"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one frozen paper slice via the benchmark runner.")
    parser.add_argument("--config", required=True, help="Path to a paper_slices/*.json file.")
    parser.add_argument("--overwrite", action="store_true", help="Re-query model outputs if they already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args()


def _write_handoff(config: str, outputs: dict[str, Path]) -> None:
    RUN_NOTES.mkdir(parents=True, exist_ok=True)
    summary_lines = [
        f"# Latest Slice Summary: {config}",
        "",
        "This slice was executed through the config-driven benchmark runner.",
        "",
        "## Produced Artifacts",
    ]
    for name, path in outputs.items():
        summary_lines.append(f"- {name}: `{path}`")
    summary_lines.extend(
        [
            "",
            "## Next Review Prompt",
            "",
            "Read README.md, docs/reproducibility.md, and this file.",
            "Check which claim this slice supports, inspect any missing cells, and choose the next config to run.",
        ]
    )
    (RUN_NOTES / "latest_slice_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (RUN_NOTES / "NEXT_SLICE.md").write_text(
        "# NEXT SLICE\n\nAfter reviewing `latest_slice_summary.md`, choose exactly one next slice.\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    runner = load_runner(args.config)
    runner.build(dry_run=args.dry_run)
    runner.run_models(dry_run=args.dry_run, overwrite=args.overwrite)
    runner.run_baselines(dry_run=args.dry_run)
    if not args.dry_run:
        outputs = runner.summarize()
        _write_handoff(args.config, outputs)
        print(f"Wrote run notes to {RUN_NOTES / 'latest_slice_summary.md'} and {RUN_NOTES / 'NEXT_SLICE.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
