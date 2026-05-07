#!/usr/bin/env python3
"""Build Sachs matched-contrast bootstrap uncertainty tables.

The tables are computed from the canonical-condition manifest emitted by the
MICAD evaluation pipeline. For each model and each contrast, the script:

1. locates the two canonical condition files in the manifest,
2. reads their `.per_row.csv` metric sidecars,
3. pairs valid parsed rows by `(data_idx, shuffle_idx)`,
4. bootstraps the paired F1 differences with a fixed random seed, and
5. writes one main-text table plus an appendix table for the remaining models.

Only valid parsed rows with nonempty directed-edge F1 are used. Contrasts with
fewer than two paired valid rows are reported as not estimable.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_ROOT = REPO_ROOT / "experiments" / "out" / "micad_paper"
DEFAULT_MANIFEST = PAPER_ROOT / "canonical_condition_results.csv"
DEFAULT_MAIN_TEX = PAPER_ROOT / "tables" / "sachs_primary_contrast_ci.tex"
DEFAULT_APPENDIX_TEX = PAPER_ROOT / "tables" / "sachs_primary_contrast_ci_appendix.tex"
DEFAULT_ALL_CSV = PAPER_ROOT / "tables" / "sachs_primary_contrast_ci_all.csv"

GRAPH = "sachs"
OBS = 5000
INTER = 200
BOOTSTRAP_SEED = 20260506
BOOTSTRAP_RESAMPLES = 20_000

MODEL_ORDER = [
    "gpt-5-mini",
    "gpt-5.2-pro",
    "Qwen/Qwen3-4B-Thinking-2507",
    "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "Qwen/Qwen2.5-7B-Instruct-1M",
    "Qwen/Qwen2.5-14B-Instruct-1M",
    "Qwen/Qwen2.5-72B-Instruct-AWQ",
    "meta-llama/Meta-Llama-3.1-8B",
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct",
]

DISPLAY_NAME = {
    "gpt-5-mini": "GPT-5-Mini",
    "gpt-5.2-pro": "GPT-5.2-Pro",
    "Qwen/Qwen3-4B-Thinking-2507": "Qwen3-4B",
    "Qwen/Qwen3-30B-A3B-Thinking-2507": "Qwen3-30B-A3B",
    "Qwen/Qwen2.5-7B-Instruct-1M": "Qwen2.5-7B",
    "Qwen/Qwen2.5-14B-Instruct-1M": "Qwen2.5-14B",
    "Qwen/Qwen2.5-72B-Instruct-AWQ": "Qwen2.5-72B",
    "meta-llama/Meta-Llama-3.1-8B": "Llama-3.1-8B",
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct": "Llama-3.1-70B-Instruct",
}


@dataclass(frozen=True)
class Condition:
    obs: int
    inter: int
    semantic: str
    fmt: str


@dataclass(frozen=True)
class ContrastSpec:
    key: str
    value_name: str
    value_formula: str
    left: Condition
    right: Condition


CONTRASTS = [
    ContrastSpec(
        key="mixed_gain_real_summary_minus_names_only",
        value_name="Data gain",
        value_formula=r"\texttt{real summary} $-$ \texttt{names-only}",
        left=Condition(OBS, INTER, "real", "summary"),
        right=Condition(0, 0, "names_only", "names_only"),
    ),
    ContrastSpec(
        key="anonymization_drop_real_summary_minus_anon_summary",
        value_name="Anon. drop",
        value_formula=r"\texttt{real summary} $-$ \texttt{anon summary}",
        left=Condition(OBS, INTER, "real", "summary"),
        right=Condition(OBS, INTER, "anon", "summary"),
    ),
    ContrastSpec(
        key="format_gap_real_summary_minus_real_tabular",
        value_name="Format gap",
        value_formula=r"\texttt{real summary} $-$ \texttt{real tabular}",
        left=Condition(OBS, INTER, "real", "summary"),
        right=Condition(OBS, INTER, "real", "matrix"),
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--main-tex", type=Path, default=DEFAULT_MAIN_TEX)
    parser.add_argument("--appendix-tex", type=Path, default=DEFAULT_APPENDIX_TEX)
    parser.add_argument("--all-csv", type=Path, default=DEFAULT_ALL_CSV)
    parser.add_argument("--main-model", default="gpt-5.2-pro")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def canonical_rows(manifest: Path) -> dict[tuple[str, Condition], Path]:
    rows = read_csv(manifest)
    out: dict[tuple[str, Condition], Path] = {}
    for row in rows:
        method = row.get("method", "")
        if row.get("graph") != GRAPH or method not in DISPLAY_NAME:
            continue
        try:
            condition = Condition(
                obs=int(float(row.get("obs", ""))),
                inter=int(float(row.get("inter", ""))),
                semantic=row.get("semantic", ""),
                fmt=row.get("format", ""),
            )
        except ValueError:
            continue
        path_value = row.get("path", "")
        if path_value:
            out[(method, condition)] = Path(path_value)
    return out


def metric_sidecar(path: Path) -> Path:
    sidecar = Path(f"{path}.per_row.csv")
    if sidecar.exists():
        return sidecar
    if path.name.endswith(".per_row.csv") and path.exists():
        return path
    raise FileNotFoundError(f"Missing per-row metric sidecar for {path}")


def read_f1_by_seed(path: Path) -> dict[tuple[int, int], float]:
    rows = read_csv(metric_sidecar(path))
    values: dict[tuple[int, int], float] = {}
    for row in rows:
        raw_f1 = row.get("f1", "")
        if raw_f1 in {"", "nan", "NaN", "None", None}:
            continue
        try:
            f1 = float(raw_f1)
            data_idx = int(float(row.get("data_idx", "0")))
            shuffle_idx = int(float(row.get("shuffle_idx", "0")))
        except ValueError:
            continue
        if math.isfinite(f1):
            values[(data_idx, shuffle_idx)] = f1
    return values


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def bootstrap_interval(differences: list[float], *, resamples: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(differences)
    means = []
    for _ in range(resamples):
        means.append(sum(differences[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return percentile(means, 0.025), percentile(means, 0.975)


def summarize_contrast(
    rows: dict[tuple[str, Condition], Path],
    method: str,
    spec: ContrastSpec,
    *,
    resamples: int,
    seed: int,
) -> dict[str, str]:
    left_path = rows.get((method, spec.left))
    right_path = rows.get((method, spec.right))
    base = {
        "model": DISPLAY_NAME[method],
        "method": method,
        "contrast": spec.key,
        "value_name": spec.value_name,
        "value_formula": spec.value_formula,
        "paired_valid_runs": "0",
        "mean_delta_f1": "",
        "ci_low": "",
        "ci_high": "",
        "left_file": left_path.name if left_path else "",
        "right_file": right_path.name if right_path else "",
    }
    if left_path is None or right_path is None:
        return base

    left = read_f1_by_seed(left_path)
    right = read_f1_by_seed(right_path)
    paired_keys = sorted(set(left) & set(right))
    differences = [left[key] - right[key] for key in paired_keys]
    base["paired_valid_runs"] = str(len(differences))
    if len(differences) < 2:
        return base

    mean = sum(differences) / len(differences)
    low, high = bootstrap_interval(
        differences,
        resamples=resamples,
        seed=seed + MODEL_ORDER.index(method) * 101 + CONTRASTS.index(spec),
    )
    base["mean_delta_f1"] = f"{mean:.6f}"
    base["ci_low"] = f"{low:.6f}"
    base["ci_high"] = f"{high:.6f}"
    return base


def fmt_signed(value: str) -> str:
    if not value:
        return "--"
    return f"{float(value):+.3f}"


def fmt_interval(row: dict[str, str]) -> str:
    if not row["ci_low"] or not row["ci_high"]:
        return "--"
    return rf"[{fmt_signed(row['ci_low'])},\,{fmt_signed(row['ci_high'])}]"


def fmt_tex_int(value: int) -> str:
    return f"{value:,}".replace(",", r"{,}")


def main_table(rows: list[dict[str, str]], model: str, *, resamples: int) -> str:
    selected = [row for row in rows if row["method"] == model]
    body = []
    for row in selected:
        body.append(
            "\n".join(
                [
                    f"{row['value_name']} & {row['value_formula']}",
                    f"  & {row['paired_valid_runs']} & ${fmt_signed(row['mean_delta_f1'])}$ & ${fmt_interval(row)}$ \\\\",
                ]
            )
        )
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\caption{Bootstrap uncertainty for primary Sachs matched contrasts for",
            rf"{DISPLAY_NAME[model]} at $(N,M)=({OBS},{INTER})$.",
            rf"Intervals are percentile bootstrap intervals over paired valid runs using {fmt_tex_int(resamples)} resamples.",
            r"Contrasts pair runs by the same data-realization index; with five seeds,",
            r"these intervals are descriptive uncertainty annotations rather than",
            r"high-powered significance tests.}",
            r"\label{tab:sachs_primary_contrast_ci}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}p{0.13\linewidth}p{0.35\linewidth}ccc@{}}",
            r"\toprule",
            r" & Formula & # runs & Mean $\Delta F_1$ & 95\% bootstrap interval \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def appendix_table(rows: list[dict[str, str]], main_model: str, *, resamples: int) -> str:
    body = []
    for method in MODEL_ORDER:
        if method == main_model:
            continue
        display = DISPLAY_NAME[method]
        model_rows = [row for row in rows if row["method"] == method]
        for i, row in enumerate(model_rows):
            model_cell = rf"\multirow{{3}}{{*}}{{{display}}}" if i == 0 else ""
            body.append(
                " & ".join(
                    [
                        model_cell,
                        row["value_name"],
                        row["value_formula"],
                        row["paired_valid_runs"],
                        f"${fmt_signed(row['mean_delta_f1'])}$",
                        f"${fmt_interval(row)}$",
                    ]
                )
                + r" \\"
            )
        body.append(r"\addlinespace[0.25em]")
    if body and body[-1].startswith(r"\addlinespace"):
        body.pop()

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\caption{Bootstrap uncertainty for primary Sachs matched contrasts for the remaining nine evaluated models.",
            rf"The GPT-5.2-Pro table is shown in the main text. Intervals use {fmt_tex_int(resamples)} percentile-bootstrap resamples over paired valid seed-level F1 differences.",
            r"Cells with fewer than two paired valid rows are not estimable and are marked ``--''.}",
            r"\label{tab:sachs_primary_contrast_ci_appendix}",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{@{}p{0.16\textwidth}p{0.15\textwidth}p{0.29\textwidth}ccc@{}}",
            r"\toprule",
            r"Model & Value name & Value formula & Paired runs & Mean $\Delta F_1$ & 95\% bootstrap interval \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )


def main() -> int:
    args = parse_args()
    rows_by_condition = canonical_rows(args.manifest)
    summaries: list[dict[str, str]] = []
    for method in MODEL_ORDER:
        for contrast in CONTRASTS:
            summaries.append(
                summarize_contrast(
                    rows_by_condition,
                    method,
                    contrast,
                    resamples=args.resamples,
                    seed=args.seed,
                )
            )

    fields = [
        "model",
        "method",
        "contrast",
        "value_name",
        "value_formula",
        "paired_valid_runs",
        "mean_delta_f1",
        "ci_low",
        "ci_high",
        "left_file",
        "right_file",
    ]
    write_csv(args.all_csv, summaries, fields)
    write_text(args.main_tex, main_table(summaries, args.main_model, resamples=args.resamples))
    write_text(args.appendix_tex, appendix_table(summaries, args.main_model, resamples=args.resamples))
    print(args.all_csv)
    print(args.main_tex)
    print(args.appendix_tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
