#!/usr/bin/env python3
"""Unified dispatcher for figure-generation scripts.

This keeps the existing plotting scripts runnable while giving new workflows a
single entrypoint:

    python3 scripts/plot_figures.py qwen3 ladder --obs 5000 --inter 200
    python3 scripts/plot_figures.py micad paper
    python3 scripts/plot_figures.py sachs figure1 --sweep int
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Sequence

from figures.common import run_script


@dataclass(frozen=True)
class FigureCommand:
    group: str
    name: str
    script: str
    description: str


COMMANDS: tuple[FigureCommand, ...] = (
    FigureCommand("sachs", "collect", "collect_sachs_figure1.py", "collect Sachs Figure 1 summary/audit tables"),
    FigureCommand("sachs", "figure1", "plot_sachs_figure1.py", "plot Sachs observational or interventional sweep"),
    FigureCommand("sachs", "figure2", "plot_sachs_figure2.py", "plot MICAD-Bench specification schematic"),
    FigureCommand("micad", "collect", "collect_micad_paper_results.py", "collect MICAD paper-ready result tables"),
    FigureCommand("micad", "valid-rate-tables", "generate_micad_valid_rate_tables.py", "generate MICAD valid-run coverage tables"),
    FigureCommand("micad", "paper", "plot_micad_paper_figures.py", "plot MICAD paper figures from collected tables"),
    FigureCommand("micad", "semantic-heatmap", "plot_semantic_only_heatmap.py", "plot semantic-only MICAD heatmap"),
    FigureCommand("qwen3", "maintext", "plot_qwen3_posttraining_maintext.py", "plot Qwen3 base-vs-posttraining main-text figure"),
    FigureCommand("qwen3", "ladder", "plot_qwen3_finetuned_ladder.py", "plot Qwen3 fine-tuned evidence ladder"),
    FigureCommand("qwen3", "data-use-gain", "plot_qwen3_data_use_gain.py", "plot fine-tuning data-use gains"),
    FigureCommand("qwen3", "budget-map", "plot_obs_int_budget_map.py", "plot obs/int budget map"),
    FigureCommand("qwen3", "diagnostics", "plot_qwen3_base_vs_finetuned_by_graph.py", "plot older Qwen3 diagnostic comparisons"),
    FigureCommand("dataset", "composition", "plot_dataset_composition.py", "plot benchmark dataset composition"),
    FigureCommand("audit", "llm-cd", "plot_llm_cd_audit.py", "plot LLM-CD audit summary"),
)

ALIASES = {
    ("sachs", "fig1"): ("sachs", "figure1"),
    ("sachs", "fig2"): ("sachs", "figure2"),
    ("micad", "heatmap"): ("micad", "semantic-heatmap"),
    ("qwen3", "gain"): ("qwen3", "data-use-gain"),
    ("qwen3", "budget"): ("qwen3", "budget-map"),
    ("qwen3", "base-vs-ft"): ("qwen3", "diagnostics"),
}


def _command_map() -> dict[tuple[str, str], FigureCommand]:
    return {(cmd.group, cmd.name): cmd for cmd in COMMANDS}


def _print_usage() -> None:
    print("Usage: python3 scripts/plot_figures.py <group> <command> [script args...]")
    print()
    print("Examples:")
    print("  python3 scripts/plot_figures.py sachs figure1 --sweep int")
    print("  python3 scripts/plot_figures.py micad collect")
    print("  python3 scripts/plot_figures.py micad paper")
    print("  python3 scripts/plot_figures.py qwen3 ladder --obs 5000 --inter 200")
    print()
    _print_commands()


def _print_commands(group_filter: str | None = None) -> None:
    groups = sorted({cmd.group for cmd in COMMANDS})
    for group in groups:
        if group_filter is not None and group != group_filter:
            continue
        rows = [cmd for cmd in COMMANDS if cmd.group == group]
        if not rows:
            continue
        print(f"{group}:")
        width = max(len(cmd.name) for cmd in rows)
        for cmd in rows:
            print(f"  {cmd.name.ljust(width)}  {cmd.description}")


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0] in {"-h", "--help"}:
        _print_usage()
        return 0
    if raw_args[0] == "--list":
        _print_commands()
        return 0

    group = raw_args.pop(0)
    command_map = _command_map()
    if group not in {cmd.group for cmd in COMMANDS}:
        print(f"Unknown figure group: {group}", file=sys.stderr)
        print(file=sys.stderr)
        _print_usage()
        return 2

    if not raw_args or raw_args[0] in {"-h", "--help"}:
        _print_commands(group)
        return 0

    name = raw_args.pop(0)
    key = ALIASES.get((group, name), (group, name))
    cmd = command_map.get(key)
    if cmd is None:
        print(f"Unknown {group} figure command: {name}", file=sys.stderr)
        print(file=sys.stderr)
        _print_commands(group)
        return 2

    if raw_args and raw_args[0] == "--":
        raw_args = raw_args[1:]
    return run_script(cmd.script, raw_args)


if __name__ == "__main__":
    raise SystemExit(main())

