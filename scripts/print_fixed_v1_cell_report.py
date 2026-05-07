#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Iterable


DEFAULT_COLUMNS = [
    ("cfg", "config_index"),
    ("cue", "semantic_cue"),
    ("repr", "data_representation"),
    ("N", "obs_per_prompt"),
    ("M", "int_per_combo"),
    ("rows", "rows"),
    ("valid", "valid_rows"),
    ("fmt", "format_rate"),
    ("F1", "avg_f1"),
    ("SHD", "avg_shd"),
    ("acyc", "acyclic_rate"),
    ("skelF1", "avg_skeleton_f1"),
]
NUMERIC_COLUMNS = {
    "format_rate",
    "avg_f1",
    "avg_shd",
    "acyclic_rate",
    "avg_skeleton_f1",
}


def _read_rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(raw: object) -> float | None:
    try:
        val = float(str(raw))
    except Exception:
        return None
    if math.isnan(val):
        return None
    return val


def _fmt(row: dict[str, str], key: str, digits: int) -> str:
    raw = row.get(key, "")
    if key not in NUMERIC_COLUMNS:
        return str(raw)
    val = _to_float(raw)
    if val is None:
        return ""
    return f"{val:.{digits}f}"


def _sort_key(row: dict[str, str]) -> tuple[int, int, int, int]:
    cue_rank = {
        "names_only": 0,
        "names_only_anonymized": 1,
        "real-name": 2,
        "anonymized": 3,
    }.get(row.get("semantic_cue", ""), 9)
    repr_rank = {
        "none": 0,
        "summary": 1,
        "tabular": 2,
        "matrix": 2,
    }.get(row.get("data_representation", ""), 9)
    try:
        obs = int(row.get("obs_per_prompt") or 0)
    except ValueError:
        obs = 0
    try:
        inter = int(row.get("int_per_combo") or 0)
    except ValueError:
        inter = 0
    return (obs, inter, cue_rank, repr_rank)


def _build_table(rows: list[dict[str, str]], *, digits: int) -> tuple[list[str], list[list[str]]]:
    headers = [header for header, _ in DEFAULT_COLUMNS]
    body = [[_fmt(row, key, digits) for _, key in DEFAULT_COLUMNS] for row in rows]
    return headers, body


def _print_plain(headers: list[str], body: list[list[str]]) -> None:
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in body)) if body else len(headers[i])
        for i in range(len(headers))
    ]
    print("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in body:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))


def _print_markdown(headers: list[str], body: list[list[str]]) -> None:
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in body:
        print("| " + " | ".join(row) + " |")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a compact table from a CausalMix fixed-v1 cell report CSV.")
    parser.add_argument(
        "report_csv",
        nargs="?",
        default=None,
        help="Path to cell_report_*.csv. Defaults to newest experiments/responses_fixed_v1/cell_report_*.csv.",
    )
    parser.add_argument("--markdown", action="store_true", help="Print a Markdown table.")
    parser.add_argument("--digits", type=int, default=3, help="Decimal places for metric columns.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.report_csv:
        path = Path(args.report_csv)
    else:
        candidates = sorted(Path("experiments/responses_fixed_v1").glob("cell_report_*.csv"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise SystemExit("No cell_report_*.csv found under experiments/responses_fixed_v1.")
        path = candidates[-1]

    rows = _read_rows(path)
    rows.sort(key=_sort_key)
    print(f"# {path}")
    headers, body = _build_table(rows, digits=args.digits)
    if args.markdown:
        _print_markdown(headers, body)
    else:
        _print_plain(headers, body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
