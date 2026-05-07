#!/usr/bin/env python3
"""Plot the Sachs observational-budget Figure 1 for MICAD.

This version fixes the interventional budget at M=0 and sweeps observational
budget N over 0, 1000, 2000, 3000, 4000, and 5000.  The N=0 point is the
names-only semantic baseline for the LLM curves.  Classical observational
baselines are PC and GES.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from plot_style import (
    ANNOTATION_FONT,
    AXIS_LABEL_FONT,
    LEGEND_FONT,
    SUPTITLE_FONT,
    TICK_FONT,
    TITLE_FONT,
    TITLE_WEIGHT,
    apply_paper_style,
    ensure_mpl_config,
)

ensure_mpl_config()

import matplotlib as mpl


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_INPUT = REPO_ROOT / "benchmark_runs" / "sachs_figure1" / "figure1_summary.csv"
DEFAULT_RESPONSE_SUMMARY = REPO_ROOT / "experiments" / "responses" / "sachs" / "eval_summary.csv"
PAPER_FIGURES_DIR = REPO_ROOT / "paper_figures"
DEFAULT_OUT_DIR = PAPER_FIGURES_DIR
OBS_BUDGETS = [0, 1000, 2000, 3000, 4000, 5000]
CLASSICAL_OBS_BUDGETS = [1000, 2000, 3000, 4000, 5000]
OBS_POS = {budget: index for index, budget in enumerate(OBS_BUDGETS)}
INT_BUDGETS = [0, 50, 100, 200]
CLASSICAL_INT_BUDGETS = [50, 100, 200]
INT_POS = {budget: index for index, budget in enumerate(INT_BUDGETS)}
SEMANTIC_FLOOR_F1 = 0.50
ZERO_MATRIX_F1 = 0.0
ZERO_MATRIX_SHD = 17.0


@dataclass(frozen=True)
class SummaryRow:
    line_id: str
    system: str
    naming_regime: str
    obs_n: int
    int_n: int
    n_valid: int
    f1_mean: float
    f1_ci95_halfwidth: float
    shd_mean: float
    shd_ci95_halfwidth: float


def _configure_matplotlib() -> None:
    ensure_mpl_config()
    apply_paper_style(mpl)


def _read_summary(path: Path) -> list[SummaryRow]:
    rows: list[SummaryRow] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            n_valid = int(float(raw["n_valid"]))
            shd_sd = float(raw.get("shd_sd") or 0.0)
            rows.append(
                SummaryRow(
                    line_id=str(raw["line_id"]),
                    system=str(raw["system"]),
                    naming_regime=str(raw["naming_regime"]),
                    obs_n=int(float(raw["obs_n"])),
                    int_n=int(float(raw["int_n"])),
                    n_valid=n_valid,
                    f1_mean=float(raw["f1_mean"]),
                    f1_ci95_halfwidth=float(raw.get("f1_ci95_halfwidth") or 0.0),
                    shd_mean=float(raw["shd_mean"]),
                    shd_ci95_halfwidth=1.96 * shd_sd / math.sqrt(max(n_valid, 1)),
                )
            )
    return rows


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _ci95_halfwidth(sd: float | None, n_valid: int) -> float:
    if sd is None or n_valid <= 1:
        return 0.0
    return 1.96 * sd / math.sqrt(n_valid)


def _first_float(row: dict[str, str], *keys: str) -> float | None:
    for key in keys:
        value = _float_or_none(row.get(key))
        if value is not None:
            return value
    return None


def _int_or_default(value: object, default: int = -1) -> int:
    if value in (None, ""):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _naming_regime(row: dict[str, str]) -> str:
    naming = str(row.get("naming_regime") or "").strip().lower()
    if naming:
        return naming
    if row.get("prompt_style") == "names_only":
        return "names_only"
    anonymize = _int_or_default(row.get("anonymize"), default=0)
    return "anonymized" if anonymize else "real"


def _is_zero_prediction(row: dict[str, str]) -> bool:
    num_pred_edges = _first_float(row, "num_pred_edges")
    tp = _first_float(row, "avg_TP")
    fp = _first_float(row, "avg_FP")
    true_edges = _first_float(row, "true_num_edges", "avg_FN")
    return (
        num_pred_edges == 0.0
        and tp == 0.0
        and fp == 0.0
        and true_edges is not None
        and true_edges > 0.0
    )


def _candidate_rank(row: dict[str, str], *, model: str, kind: str) -> tuple[int, int, str]:
    response_csv = row.get("response_csv", "")
    valid_rows = int(float(row.get("valid_rows") or 0))
    if kind == "names_only":
        exact = f"responses_names_only_p5_{model}.csv"
        if response_csv.endswith(exact):
            return (0, -valid_rows, response_csv)
        if f"responses_names_only_p5_" in response_csv and response_csv.endswith(f"_{model}.csv"):
            return (1, -valid_rows, response_csv)
        return (2, -valid_rows, response_csv)
    if kind == "llm_real":
        exact = f"shuf1_p5_summary_joint_{model}.csv"
        if response_csv.endswith(exact):
            return (0, -valid_rows, response_csv)
        if "shuf1_p5" in response_csv and "summary_joint" in response_csv:
            return (1, -valid_rows, response_csv)
        if "summary_joint" in response_csv:
            return (2, -valid_rows, response_csv)
        return (3, -valid_rows, response_csv)
    if kind == "enco":
        if f"_ENCO_seed" in response_csv:
            return (0, -valid_rows, response_csv)
        return (1, -valid_rows, response_csv)
    return (99, -valid_rows, response_csv)


def _summary_row_from_response(
    row: dict[str, str],
    *,
    line_id: str,
    system: str,
    naming_regime: str,
    allow_zero_prediction_f1: bool = False,
) -> SummaryRow:
    n_valid = int(float(row.get("valid_rows") or row.get("num_rows") or 0))
    f1_mean = _first_float(row, "avg_f1", "avg_F1")
    if f1_mean is None and allow_zero_prediction_f1 and _is_zero_prediction(row):
        f1_mean = 0.0
    shd_mean = _float_or_none(row.get("avg_shd"))
    if f1_mean is None or shd_mean is None or n_valid <= 0:
        raise ValueError("Cannot convert incomplete response-summary row.")
    f1_sd = _first_float(row, "var_f1_sd", "avg_f1_sd")
    shd_sd = _first_float(row, "var_shd_sd", "avg_shd_sd")
    return SummaryRow(
        line_id=line_id,
        system=system,
        naming_regime=naming_regime,
        obs_n=_int_or_default(row.get("obs_n"), default=0),
        int_n=_int_or_default(row.get("int_n"), default=0),
        n_valid=n_valid,
        f1_mean=f1_mean,
        f1_ci95_halfwidth=_ci95_halfwidth(f1_sd, n_valid),
        shd_mean=shd_mean,
        shd_ci95_halfwidth=_ci95_halfwidth(shd_sd, n_valid),
    )


def _read_intervention_summary(path: Path, *, llm_model: str, fixed_obs_n: int = 0) -> list[SummaryRow]:
    with path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))

    rows: list[SummaryRow] = []
    semantic_candidates = [
        row
        for row in raw_rows
        if row.get("model") == llm_model
        and row.get("prompt_style") == "names_only"
        and int(float(row.get("valid_rows") or 0)) > 0
        and _float_or_none(row.get("avg_f1")) is not None
    ]
    if not semantic_candidates:
        raise ValueError(f"Missing names-only semantic row for {llm_model}.")
    semantic = sorted(semantic_candidates, key=lambda row: _candidate_rank(row, model=llm_model, kind="names_only"))[0]
    rows.append(
        _summary_row_from_response(
            semantic,
            line_id="semantic_floor",
            system=llm_model,
            naming_regime="names_only",
        )
    )

    for budget in INT_BUDGETS:
        llm_candidates = [
            row
            for row in raw_rows
            if row.get("model") == llm_model
            and row.get("prompt_style") == "summary"
            and _naming_regime(row) == "real"
            and _int_or_default(row.get("obs_n")) == fixed_obs_n
            and _int_or_default(row.get("int_n")) == budget
            and int(float(row.get("valid_rows") or 0)) > 0
            and _float_or_none(row.get("avg_f1")) is not None
        ]
        if llm_candidates:
            rows.append(
                _summary_row_from_response(
                    sorted(llm_candidates, key=lambda row: _candidate_rank(row, model=llm_model, kind="llm_real"))[0],
                    line_id="llm_real",
                    system=llm_model,
                    naming_regime="real",
                )
            )

        enco_candidates = [
            row
            for row in raw_rows
            if row.get("model") == "ENCO"
            and _int_or_default(row.get("obs_n")) == fixed_obs_n
            and _int_or_default(row.get("int_n")) == budget
            and int(float(row.get("valid_rows") or 0)) > 0
            and _float_or_none(row.get("avg_shd")) is not None
            and (_first_float(row, "avg_f1", "avg_F1") is not None or _is_zero_prediction(row))
        ]
        if enco_candidates:
            rows.append(
                _summary_row_from_response(
                    sorted(enco_candidates, key=lambda row: _candidate_rank(row, model=llm_model, kind="enco"))[0],
                    line_id="enco_anchor",
                    system="ENCO",
                    naming_regime="anonymized",
                    allow_zero_prediction_f1=True,
                )
            )
    return rows


def _read_observation_summary(summary_path: Path, response_summary_path: Path, *, llm_model: str) -> list[SummaryRow]:
    reference_rows = _read_summary(summary_path)
    rows = [row for row in reference_rows if row.line_id == "ges_anchor"]

    with response_summary_path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))

    semantic_candidates = [
        row
        for row in raw_rows
        if row.get("model") == llm_model
        and row.get("prompt_style") == "names_only"
        and int(float(row.get("valid_rows") or 0)) > 0
        and _float_or_none(row.get("avg_f1")) is not None
    ]
    if not semantic_candidates:
        raise ValueError(f"Missing names-only semantic row for {llm_model}.")
    semantic = sorted(semantic_candidates, key=lambda row: _candidate_rank(row, model=llm_model, kind="names_only"))[0]
    rows.append(
        _summary_row_from_response(
            semantic,
            line_id="semantic_floor",
            system=llm_model,
            naming_regime="names_only",
        )
    )

    for budget in CLASSICAL_OBS_BUDGETS:
        llm_candidates = [
            row
            for row in raw_rows
            if row.get("model") == llm_model
            and row.get("prompt_style") == "summary"
            and _naming_regime(row) == "real"
            and _int_or_default(row.get("obs_n")) == budget
            and _int_or_default(row.get("int_n")) == 0
            and int(float(row.get("valid_rows") or 0)) > 0
            and _float_or_none(row.get("avg_f1")) is not None
        ]
        if llm_candidates:
            rows.append(
                _summary_row_from_response(
                    sorted(llm_candidates, key=lambda row: _candidate_rank(row, model=llm_model, kind="llm_real"))[0],
                    line_id="llm_real",
                    system=llm_model,
                    naming_regime="real",
                )
            )
    return rows


def _select(rows: Iterable[SummaryRow], line_id: str, *, int_n: int = 0) -> list[SummaryRow]:
    return sorted(
        (row for row in rows if row.line_id == line_id and row.int_n == int_n),
        key=lambda row: row.obs_n,
    )


def _select_by_obs(rows: Iterable[SummaryRow], line_id: str, *, obs_n: int = 0) -> list[SummaryRow]:
    return sorted(
        (row for row in rows if row.line_id == line_id and row.obs_n == obs_n),
        key=lambda row: row.int_n,
    )


def _by_obs(rows: Iterable[SummaryRow]) -> dict[int, SummaryRow]:
    result: dict[int, SummaryRow] = {}
    for row in rows:
        if row.obs_n in result:
            raise ValueError(f"Duplicate row for {row.line_id} at obs_n={row.obs_n}, int_n={row.int_n}.")
        result[row.obs_n] = row
    return result


def _by_int(rows: Iterable[SummaryRow]) -> dict[int, SummaryRow]:
    result: dict[int, SummaryRow] = {}
    for row in rows:
        if row.int_n in result:
            raise ValueError(f"Duplicate row for {row.line_id} at obs_n={row.obs_n}, int_n={row.int_n}.")
        result[row.int_n] = row
    return result


def _metric(row: SummaryRow, metric: str) -> tuple[float, float]:
    if metric == "f1":
        return row.f1_mean, row.f1_ci95_halfwidth
    if metric == "shd":
        return row.shd_mean, row.shd_ci95_halfwidth
    raise ValueError(f"Unsupported metric: {metric}")


def _zero_matrix_row(
    *,
    line_id: str,
    system: str,
    naming_regime: str,
    obs_n: int,
    int_n: int,
) -> SummaryRow:
    return SummaryRow(
        line_id=line_id,
        system=system,
        naming_regime=naming_regime,
        obs_n=obs_n,
        int_n=int_n,
        n_valid=1,
        f1_mean=ZERO_MATRIX_F1,
        f1_ci95_halfwidth=0.0,
        shd_mean=ZERO_MATRIX_SHD,
        shd_ci95_halfwidth=0.0,
    )


def _metric_config(metric: str, all_rows: list[SummaryRow]) -> dict[str, object]:
    if metric == "f1":
        return {
            "ylabel": "F1",
            "ylim": (-0.035, 1.05),
            "yticks": [0.0, 0.25, 0.50, 0.75, 1.0],
            "yticklabels": ["0.00", "0.25", "0.50", "0.75", "1.00"],
            "semantic_label": "Semantic baseline",
        }
    if metric == "shd":
        max_y = max(row.shd_mean for row in all_rows)
        y_max = max(22.0, math.ceil((max_y + 1.0) / 2.0) * 2.0)
        return {
            "ylabel": "SHD",
            "ylim": (0.0, y_max),
            "yticks": list(range(0, int(y_max) + 1, 5)),
            "yticklabels": None,
            "semantic_label": "Semantic baseline",
        }
    raise ValueError(f"Unsupported metric: {metric}")


def _write_formats(fig, out_dir: Path, basename: str, formats: list[str]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        out_path = out_dir / f"{basename}.{fmt}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        written.append(out_path)
    return written


def _display_model_name(model: str) -> str:
    if model == "gpt-5-mini":
        return "GPT-5-mini"
    if model.lower() == "gpt-5.2-pro":
        return "GPT-5.2-Pro"
    return model


def _model_slug(model: str) -> str:
    return (
        model.lower()
        .replace("/", "-")
        .replace(" ", "-")
        .replace(".", "")
        .replace("_", "-")
    )


def _series_for_obs(
    row_map: dict[int, SummaryRow],
    budgets: list[int],
    *,
    metric: str,
    strict: bool,
    label: str,
) -> tuple[list[int], list[float], list[float]]:
    missing = [budget for budget in budgets if budget not in row_map]
    if missing:
        print(f"[warn] Missing {label} rows for obs budgets {missing} at int_n=0.", file=sys.stderr)
    if strict and missing:
        raise ValueError(f"Missing {label} rows for obs budgets {missing} at int_n=0.")
    xs: list[int] = []
    ys: list[float] = []
    yerr: list[float] = []
    for budget in budgets:
        row = row_map.get(budget)
        if row is None:
            continue
        value, err = _metric(row, metric)
        xs.append(budget)
        ys.append(value)
        yerr.append(err)
    return xs, ys, yerr


def _series_for_int(
    row_map: dict[int, SummaryRow],
    budgets: list[int],
    *,
    metric: str,
    strict: bool,
    label: str,
) -> tuple[list[int], list[float], list[float]]:
    missing = [budget for budget in budgets if budget not in row_map]
    if missing:
        print(f"[warn] Missing {label} rows for interventional budgets {missing} at obs_n=0.", file=sys.stderr)
    if strict and missing:
        raise ValueError(f"Missing {label} rows for interventional budgets {missing} at obs_n=0.")
    xs: list[int] = []
    ys: list[float] = []
    yerr: list[float] = []
    for budget in budgets:
        row = row_map.get(budget)
        if row is None:
            continue
        value, err = _metric(row, metric)
        xs.append(budget)
        ys.append(value)
        yerr.append(err)
    return xs, ys, yerr


def _last_present(row_map: dict[int, SummaryRow], budgets: list[int]) -> SummaryRow:
    for budget in reversed(budgets):
        if budget in row_map:
            return row_map[budget]
    raise ValueError("No rows available for requested budgets.")


def _bounded_band(values: list[float], errors: list[float], upper: float) -> tuple[list[float], list[float]]:
    return (
        [max(0.0, y - err) for y, err in zip(values, errors)],
        [min(upper, y + err) for y, err in zip(values, errors)],
    )


def _plot_intervention_metric(
    response_summary_csv: Path,
    out_dir: Path,
    basename: str,
    formats: list[str],
    metric: str,
    *,
    strict: bool,
    llm_model: str,
    fixed_obs_n: int = 0,
) -> list[Path]:
    _configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter

    rows = _read_intervention_summary(response_summary_csv, llm_model=llm_model, fixed_obs_n=fixed_obs_n)
    semantic = _by_int(_select_by_obs(rows, "semantic_floor"))
    real_data = _by_int(_select_by_obs(rows, "llm_real", obs_n=fixed_obs_n))
    enco_data = _by_int(_select_by_obs(rows, "enco_anchor", obs_n=fixed_obs_n))

    if 0 not in semantic:
        raise ValueError("Missing semantic_floor row for obs_n=0, int_n=0.")

    real_with_floor = {0: semantic[0], **real_data} if fixed_obs_n == 0 else real_data
    real_x, real_y, real_err = _series_for_int(
        real_with_floor,
        INT_BUDGETS,
        metric=metric,
        strict=strict,
        label="llm_real/semantic_floor",
    )
    enco_x, enco_y, enco_err = _series_for_int(
        enco_data,
        INT_BUDGETS,
        metric=metric,
        strict=strict,
        label="ENCO",
    )

    if not real_x:
        raise ValueError(f"No LLM rows available for requested interventional budgets at fixed N={fixed_obs_n}.")
    if not enco_x:
        raise ValueError(f"No ENCO rows available for requested interventional budgets at fixed N={fixed_obs_n}.")

    llm_label = _display_model_name(_last_present(real_with_floor, INT_BUDGETS).system)
    cfg = _metric_config(metric, rows)

    semantic_value, _ = _metric(semantic[0], metric)
    semantic_plot_value = SEMANTIC_FLOOR_F1 if metric == "f1" else semantic_value
    if metric == "f1" and fixed_obs_n == 0:
        real_y = [SEMANTIC_FLOOR_F1 if x == 0 else y for x, y in zip(real_x, real_y)]
        real_err = [0.0 if x == 0 else err for x, err in zip(real_x, real_err)]
        if 0 not in enco_x:
            enco_x = [0, *enco_x]
            enco_y = [0.0, *enco_y]
            enco_err = [0.0, *enco_err]
    semantic_color = "#7B5EA7"
    mixed_color = "#59A14F"
    enco_color = "#E07B39"

    plt.style.use("seaborn-v0_8-whitegrid")
    apply_paper_style(mpl)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    real_pos = [INT_POS[x] for x in real_x]
    ax.fill_between(
        real_pos,
        [max(0.0, y - err) for y, err in zip(real_y, real_err)],
        [min(float(cfg["ylim"][1]), y + err) for y, err in zip(real_y, real_err)],
        color=mixed_color,
        alpha=0.12,
        linewidth=0,
        zorder=3,
    )
    ax.plot(
        real_pos,
        real_y,
        color=mixed_color,
        marker="o",
        markersize=6.5,
        linewidth=2.6,
        label=f"{llm_label}: Real names",
        zorder=5,
    )
    ax.plot(
        [INT_POS[x] for x in enco_x],
        enco_y,
        color=enco_color,
        marker="X",
        markersize=8.0,
        linewidth=2.6,
        linestyle=(0, (2, 2)),
        label="ENCO",
        zorder=4,
    )
    enco_pos = [INT_POS[x] for x in enco_x]
    enco_lo, enco_hi = _bounded_band(enco_y, enco_err, float(cfg["ylim"][1]))
    ax.fill_between(
        enco_pos,
        enco_lo,
        enco_hi,
        color=enco_color,
        alpha=0.10,
        linewidth=0,
        zorder=2,
    )

    ax.axhline(
        semantic_plot_value,
        color=semantic_color,
        linestyle="--",
        linewidth=1.6,
        label=f"{cfg['semantic_label']} ({semantic_plot_value:.2f})",
        zorder=1,
    )

    ax.set_xlabel(f"Interventional budget M (fixed N = {fixed_obs_n})", fontsize=AXIS_LABEL_FONT)
    ax.set_ylabel(cfg["ylabel"], fontsize=AXIS_LABEL_FONT)
    if metric == "f1":
        ax.set_title(
            (
                "Interventions Help LLMs More Than ENCO Without Observations"
                if fixed_obs_n == 0
                else f"Interventions at Fixed N = {fixed_obs_n}"
            ),
            fontsize=TITLE_FONT,
            fontweight="normal",
            pad=9,
        )
    ax.set_xlim(-0.12, len(INT_BUDGETS) - 0.78)
    ax.set_ylim(*cfg["ylim"])
    ax.xaxis.set_major_locator(FixedLocator(list(range(len(INT_BUDGETS)))))
    ax.xaxis.set_major_formatter(FixedFormatter([str(budget) for budget in INT_BUDGETS]))
    ax.yaxis.set_major_locator(FixedLocator(cfg["yticks"]))
    if cfg["yticklabels"] is not None:
        ax.yaxis.set_major_formatter(FixedFormatter(cfg["yticklabels"]))

    ax.grid(alpha=0.25, color="gray", linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="both", labelsize=TICK_FONT)

    legend_handles = [
        Line2D([0], [0], color=enco_color, marker="X", markersize=8.0, linewidth=2.6, linestyle=(0, (2, 2)), label="ENCO"),
        Line2D([0], [0], color=mixed_color, marker="o", markersize=6.5, linewidth=2.6, label=f"{llm_label}: Real names"),
        Line2D(
            [0],
            [0],
            color=semantic_color,
            linestyle="--",
            linewidth=1.6,
            label=f"{cfg['semantic_label']} ({semantic_plot_value:.2f})",
        ),
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        framealpha=0.0,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=LEGEND_FONT,
        columnspacing=1.1,
        handlelength=1.8,
    )
    legend.get_frame().set_linewidth(0.8)

    fig.tight_layout()
    written = _write_formats(fig, out_dir, basename, formats)
    plt.close(fig)
    return written


def _plot_intervention_side_by_side(
    response_summary_csv: Path,
    out_dir: Path,
    basename: str,
    formats: list[str],
    *,
    strict: bool,
    llm_model: str,
    fixed_obs_n: int = 0,
) -> list[Path]:
    _configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter

    rows = _read_intervention_summary(response_summary_csv, llm_model=llm_model, fixed_obs_n=fixed_obs_n)
    semantic = _by_int(_select_by_obs(rows, "semantic_floor"))
    real_data = _by_int(_select_by_obs(rows, "llm_real", obs_n=fixed_obs_n))
    enco_data = _by_int(_select_by_obs(rows, "enco_anchor", obs_n=fixed_obs_n))

    if 0 not in semantic:
        raise ValueError("Missing semantic_floor row for obs_n=0, int_n=0.")

    real_with_floor = {0: semantic[0], **real_data} if fixed_obs_n == 0 else real_data
    llm_label = _display_model_name(_last_present(real_with_floor, INT_BUDGETS).system)
    semantic_color = "#7B5EA7"
    mixed_color = "#59A14F"
    enco_color = "#E07B39"

    plt.style.use("seaborn-v0_8-whitegrid")
    apply_paper_style(mpl)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.65))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"{llm_label} Performance on Sachs",
        fontsize=SUPTITLE_FONT,
        fontweight="normal",
        y=0.90,
    )

    def draw_metric(ax, metric: str, title: str) -> None:
        cfg = _metric_config(metric, rows)
        real_x, real_y, real_err = _series_for_int(
            real_with_floor,
            INT_BUDGETS,
            metric=metric,
            strict=strict,
            label="llm_real/semantic_floor",
        )
        enco_x, enco_y, enco_err = _series_for_int(
            enco_data,
            INT_BUDGETS,
            metric=metric,
            strict=strict,
            label="ENCO",
        )

        if not real_x:
            raise ValueError(f"No LLM rows available for requested interventional budgets at fixed N={fixed_obs_n}.")
        if not enco_x:
            raise ValueError(f"No ENCO rows available for requested interventional budgets at fixed N={fixed_obs_n}.")

        semantic_value, _ = _metric(semantic[0], metric)
        semantic_plot_value = SEMANTIC_FLOOR_F1 if metric == "f1" else semantic_value
        if metric == "f1" and fixed_obs_n == 0:
            real_y = [SEMANTIC_FLOOR_F1 if x == 0 else y for x, y in zip(real_x, real_y)]
            real_err = [0.0 if x == 0 else err for x, err in zip(real_x, real_err)]
            if 0 not in enco_x:
                enco_x = [0, *enco_x]
                enco_y = [0.0, *enco_y]
                enco_err = [0.0, *enco_err]

        real_pos = [INT_POS[x] for x in real_x]
        real_lo, real_hi = _bounded_band(real_y, real_err, float(cfg["ylim"][1]))
        ax.fill_between(real_pos, real_lo, real_hi, color=mixed_color, alpha=0.12, linewidth=0, zorder=3)
        ax.plot(
            real_pos,
            real_y,
            color=mixed_color,
            marker="o",
            markersize=6.0,
            linewidth=2.4,
            zorder=5,
        )

        enco_pos = [INT_POS[x] for x in enco_x]
        enco_lo, enco_hi = _bounded_band(enco_y, enco_err, float(cfg["ylim"][1]))
        ax.fill_between(enco_pos, enco_lo, enco_hi, color=enco_color, alpha=0.10, linewidth=0, zorder=2)
        ax.plot(
            enco_pos,
            enco_y,
            color=enco_color,
            marker="X",
            markersize=7.2,
            linewidth=2.4,
            linestyle=(0, (2, 2)),
            zorder=4,
        )
        ax.axhline(semantic_plot_value, color=semantic_color, linestyle="--", linewidth=1.5, zorder=1)

        ax.set_title(title, fontsize=TITLE_FONT, fontweight="normal", pad=0)
        ax.set_xlabel(f"Interventional budget M (fixed N = {fixed_obs_n})", fontsize=AXIS_LABEL_FONT)
        ax.set_ylabel(str(cfg["ylabel"]), fontsize=AXIS_LABEL_FONT)
        ax.set_xlim(-0.12, len(INT_BUDGETS) - 0.78)
        ax.set_ylim(*cfg["ylim"])
        ax.xaxis.set_major_locator(FixedLocator(list(range(len(INT_BUDGETS)))))
        ax.xaxis.set_major_formatter(FixedFormatter([str(budget) for budget in INT_BUDGETS]))
        ax.yaxis.set_major_locator(FixedLocator(cfg["yticks"]))
        if cfg["yticklabels"] is not None:
            ax.yaxis.set_major_formatter(FixedFormatter(cfg["yticklabels"]))
        ax.grid(alpha=0.25, color="gray", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#333333")
        ax.spines["bottom"].set_color("#333333")
        ax.tick_params(axis="both", labelsize=TICK_FONT)
        ax.set_facecolor("white")

    draw_metric(axes[0], "f1", "F1")
    draw_metric(axes[1], "shd", "SHD")

    legend_handles = [
        Line2D([0], [0], color=mixed_color, marker="o", markersize=6.0, linewidth=2.4, label=f"{llm_label} (Real names)"),
        Line2D([0], [0], color=enco_color, marker="X", markersize=7.2, linewidth=2.4, linestyle=(0, (2, 2)), label="ENCO data-only"),
        Line2D([0], [0], color=semantic_color, linestyle="--", linewidth=1.5, label="Semantic baseline"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT,
        columnspacing=1.4,
        handlelength=2.0,
    )
    fig.tight_layout(rect=[0.0, 0.12, 1.0, 0.93])
    written = _write_formats(fig, out_dir, basename, formats)
    plt.close(fig)
    return written


def _plot_metric(
    summary_csv: Path,
    response_summary_csv: Path,
    out_dir: Path,
    basename: str,
    formats: list[str],
    metric: str,
    *,
    strict: bool,
    llm_model: str,
) -> list[Path]:
    _configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter

    rows = _read_observation_summary(summary_csv, response_summary_csv, llm_model=llm_model)
    semantic = _by_obs(_select(rows, "semantic_floor"))
    real_data = _by_obs(_select(rows, "llm_real"))
    ges_data = _by_obs(_select(rows, "ges_anchor"))

    if 0 not in semantic:
        raise ValueError("Missing semantic_floor row for obs_n=0, int_n=0.")

    # Treat names-only as the N=0 point for the real-name LLM curve only.
    real_with_floor = {0: semantic[0], **real_data}

    real_x, real_y, real_err = _series_for_obs(
        real_with_floor,
        OBS_BUDGETS,
        metric=metric,
        strict=strict,
        label="llm_real/semantic_floor",
    )
    ges_x, ges_y, ges_err = _series_for_obs(
        ges_data,
        CLASSICAL_OBS_BUDGETS,
        metric=metric,
        strict=strict,
        label="GES",
    )

    if not real_x:
        raise ValueError("No LLM rows available for requested observational budgets.")
    if not ges_x:
        raise ValueError("No GES rows available for requested observational budgets.")

    llm_label = _display_model_name(_last_present(real_with_floor, OBS_BUDGETS).system)
    cfg = _metric_config(metric, rows)

    semantic_value, _ = _metric(semantic[0], metric)
    semantic_plot_value = SEMANTIC_FLOOR_F1 if metric == "f1" else semantic_value
    if metric == "f1":
        real_y = [SEMANTIC_FLOOR_F1 if x == 0 else y for x, y in zip(real_x, real_y)]
        real_err = [0.0 if x == 0 else err for x, err in zip(real_x, real_err)]
        if 0 not in ges_x:
            ges_x = [0, *ges_x]
            ges_y = [0.0, *ges_y]
            ges_err = [0.0, *ges_err]
    semantic_color = "#7B5EA7"
    mixed_color = "#59A14F"
    ges_color = "#E07B39"

    plt.style.use("seaborn-v0_8-whitegrid")
    apply_paper_style(mpl)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    real_pos = [OBS_POS[x] for x in real_x]
    ax.fill_between(
        real_pos,
        [max(0.0, y - err) for y, err in zip(real_y, real_err)],
        [min(float(cfg["ylim"][1]), y + err) for y, err in zip(real_y, real_err)],
        color=mixed_color,
        alpha=0.12,
        linewidth=0,
        zorder=3,
    )
    ax.plot(
        real_pos,
        real_y,
        color=mixed_color,
        marker="o",
        markersize=6.5,
        linewidth=2.6,
        label=f"{llm_label}: Real names",
        zorder=5,
    )
    ax.plot(
        [OBS_POS[x] for x in ges_x],
        ges_y,
        color=ges_color,
        marker="X",
        markersize=8.0,
        linewidth=2.6,
        linestyle=(0, (2, 2)),
        label="GES",
        zorder=4,
    )
    ges_lo, ges_hi = _bounded_band(ges_y, ges_err, float(cfg["ylim"][1]))
    ax.fill_between(
        [OBS_POS[x] for x in ges_x],
        ges_lo,
        ges_hi,
        color=ges_color,
        alpha=0.10,
        linewidth=0,
        zorder=2,
    )

    ax.axhline(
        semantic_plot_value,
        color=semantic_color,
        linestyle="--",
        linewidth=1.6,
        label=f"{cfg['semantic_label']} ({semantic_plot_value:.2f})",
        zorder=1,
    )

    ax.set_xlabel("Observational budget N (fixed M = 0)", fontsize=AXIS_LABEL_FONT)
    ax.set_ylabel(cfg["ylabel"], fontsize=AXIS_LABEL_FONT)
    if metric == "f1":
        ax.set_title(
            "LLMs Show Unstable Gains with More Data",
            fontsize=TITLE_FONT,
            fontweight="normal",
            pad=9,
        )
    ax.set_xlim(-0.12, len(OBS_BUDGETS) - 0.78)
    ax.set_ylim(*cfg["ylim"])
    ax.xaxis.set_major_locator(FixedLocator(list(range(len(OBS_BUDGETS)))))
    ax.xaxis.set_major_formatter(FixedFormatter([str(budget) for budget in OBS_BUDGETS]))
    ax.yaxis.set_major_locator(FixedLocator(cfg["yticks"]))
    if cfg["yticklabels"] is not None:
        ax.yaxis.set_major_formatter(FixedFormatter(cfg["yticklabels"]))

    ax.grid(alpha=0.25, color="gray", linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="both", labelsize=TICK_FONT)

    if metric == "f1":
        ax.annotate(
            "GES scales\nwith data",
            xy=(OBS_POS[ges_x[-1]], ges_y[-1]),
            xytext=(3.2, 0.91),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=ANNOTATION_FONT,
            color=ges_color,
            arrowprops=dict(arrowstyle="-", color=ges_color, lw=0.9),
        )
        ax.annotate(
            "LLM stays near\nsemantic floor",
            xy=(OBS_POS[1000], real_y[real_x.index(1000)] if 1000 in real_x else real_y[0]),
            xytext=(0.28, 0.68),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=ANNOTATION_FONT,
            color=mixed_color,
            arrowprops=dict(arrowstyle="-", color=mixed_color, lw=0.9),
        )

    legend_handles = [
        Line2D([0], [0], color=ges_color, marker="X", markersize=8.0, linewidth=2.6, linestyle=(0, (2, 2)), label="GES"),
        Line2D([0], [0], color=mixed_color, marker="o", markersize=6.5, linewidth=2.6, label=f"{llm_label}: Real names"),
        Line2D(
            [0],
            [0],
            color=semantic_color,
            linestyle="--",
            linewidth=1.6,
            label=f"{cfg['semantic_label']} ({semantic_plot_value:.2f})",
        ),
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        framealpha=0.0,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=LEGEND_FONT,
        columnspacing=1.1,
        handlelength=1.8,
    )
    legend.get_frame().set_linewidth(0.8)

    fig.tight_layout()
    written = _write_formats(fig, out_dir, basename, formats)
    plt.close(fig)
    return written


def plot(
    summary_csv: Path,
    response_summary_csv: Path,
    out_dir: Path,
    basename: str,
    formats: list[str],
    *,
    strict: bool,
    llm_model: str,
) -> list[Path]:
    written = _plot_metric(
        summary_csv,
        response_summary_csv,
        out_dir,
        basename,
        formats,
        metric="f1",
        strict=strict,
        llm_model=llm_model,
    )
    written.extend(
        _plot_metric(
            summary_csv,
            response_summary_csv,
            out_dir,
            f"{basename}_shd",
            formats,
            metric="shd",
            strict=strict,
            llm_model=llm_model,
        )
    )
    return written


def plot_combined(
    summary_csv: Path,
    response_summary_csv: Path,
    out_dir: Path,
    basename: str,
    formats: list[str],
    *,
    strict: bool,
    llm_model: str,
    fixed_obs_n: int = 0,
) -> list[Path]:
    _configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter

    obs_rows = _read_observation_summary(summary_csv, response_summary_csv, llm_model=llm_model)
    int_rows = _read_intervention_summary(response_summary_csv, llm_model=llm_model, fixed_obs_n=fixed_obs_n)
    cfg = _metric_config("f1", [*obs_rows, *int_rows])

    obs_semantic = _by_obs(_select(obs_rows, "semantic_floor"))
    obs_real = _by_obs(_select(obs_rows, "llm_real"))
    obs_ges = _by_obs(_select(obs_rows, "ges_anchor"))
    int_semantic = _by_int(_select_by_obs(int_rows, "semantic_floor"))
    int_real = _by_int(_select_by_obs(int_rows, "llm_real", obs_n=fixed_obs_n))
    int_enco = _by_int(_select_by_obs(int_rows, "enco_anchor", obs_n=fixed_obs_n))
    obs_ges_with_zero = {
        0: _zero_matrix_row(
            line_id="ges_anchor",
            system="GES",
            naming_regime="anonymized",
            obs_n=0,
            int_n=0,
        ),
        **obs_ges,
    }
    int_enco_with_zero = {
        0: _zero_matrix_row(
            line_id="enco_anchor",
            system="ENCO",
            naming_regime="anonymized",
            obs_n=fixed_obs_n,
            int_n=0,
        ),
        **int_enco,
    }

    if 0 not in obs_semantic:
        raise ValueError("Missing semantic_floor row for obs_n=0, int_n=0.")
    if 0 not in int_semantic:
        raise ValueError("Missing semantic_floor row for obs_n=0, int_n=0.")

    obs_real_with_floor = {0: obs_semantic[0], **obs_real}
    int_real_with_floor = {0: int_semantic[0], **int_real} if fixed_obs_n == 0 else int_real
    obs_x, obs_y, obs_err = _series_for_obs(
        obs_real_with_floor,
        OBS_BUDGETS,
        metric="f1",
        strict=strict,
        label="llm_real/semantic_floor",
    )
    ges_x, ges_y, ges_err = _series_for_obs(
        obs_ges_with_zero,
        OBS_BUDGETS,
        metric="f1",
        strict=strict,
        label="GES",
    )
    int_x, int_y, int_err = _series_for_int(
        int_real_with_floor,
        INT_BUDGETS,
        metric="f1",
        strict=strict,
        label="llm_real/semantic_floor",
    )
    enco_x, enco_y, enco_err = _series_for_int(
        int_enco_with_zero,
        INT_BUDGETS,
        metric="f1",
        strict=strict,
        label="ENCO",
    )

    if not obs_x or not int_x:
        raise ValueError("No LLM rows available for the combined Sachs figure.")
    if not ges_x or not enco_x:
        raise ValueError("No data-only reference rows available for the combined Sachs figure.")

    semantic_plot_value = SEMANTIC_FLOOR_F1
    obs_y = [SEMANTIC_FLOOR_F1 if x == 0 else y for x, y in zip(obs_x, obs_y)]
    obs_err = [0.0 if x == 0 else err for x, err in zip(obs_x, obs_err)]
    if fixed_obs_n == 0:
        int_y = [SEMANTIC_FLOOR_F1 if x == 0 else y for x, y in zip(int_x, int_y)]
        int_err = [0.0 if x == 0 else err for x, err in zip(int_x, int_err)]

    llm_label = _display_model_name(_last_present(int_real_with_floor, INT_BUDGETS).system)
    semantic_color = "#7B5EA7"
    mixed_color = "#59A14F"
    data_color = "#E07B39"

    plt.style.use("seaborn-v0_8-whitegrid")
    apply_paper_style(mpl)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True)
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{llm_label} Performance on Sachs", fontsize=SUPTITLE_FONT, fontweight="normal", y=0.9)

    def style_axis(ax, title: str, xlabel: str, budgets: list[int]) -> None:
        ax.set_title(title, fontsize=TITLE_FONT, fontweight="normal", pad=0)
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_FONT)
        ax.set_xlim(-0.12, len(budgets) - 0.78)
        ax.set_ylim(*cfg["ylim"])
        ax.xaxis.set_major_locator(FixedLocator(list(range(len(budgets)))))
        ax.xaxis.set_major_formatter(FixedFormatter([str(budget) for budget in budgets]))
        ax.yaxis.set_major_locator(FixedLocator(cfg["yticks"]))
        if cfg["yticklabels"] is not None:
            ax.yaxis.set_major_formatter(FixedFormatter(cfg["yticklabels"]))
        ax.grid(alpha=0.25, color="gray", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#333333")
        ax.spines["bottom"].set_color("#333333")
        ax.tick_params(axis="both", labelsize=TICK_FONT)
        ax.set_facecolor("white")

    obs_pos = [OBS_POS[x] for x in obs_x]
    obs_lo, obs_hi = _bounded_band(obs_y, obs_err, float(cfg["ylim"][1]))
    axes[0].fill_between(obs_pos, obs_lo, obs_hi, color=mixed_color, alpha=0.12, linewidth=0, zorder=3)
    axes[0].plot(obs_pos, obs_y, color=mixed_color, marker="o", markersize=6.0, linewidth=2.4, zorder=5)
    ges_pos = [OBS_POS[x] for x in ges_x]
    ges_lo, ges_hi = _bounded_band(ges_y, ges_err, float(cfg["ylim"][1]))
    axes[0].fill_between(ges_pos, ges_lo, ges_hi, color=data_color, alpha=0.10, linewidth=0, zorder=2)
    axes[0].plot(ges_pos, ges_y, color=data_color, marker="X", markersize=7.2, linewidth=2.4, linestyle=(0, (2, 2)), zorder=4)
    axes[0].axhline(semantic_plot_value, color=semantic_color, linestyle="--", linewidth=1.5, zorder=1)
    axes[0].set_ylabel("F1", fontsize=AXIS_LABEL_FONT)
    style_axis(axes[0], "Scale Up Obs. Data", "Observational budget N (fixed M = 0)", OBS_BUDGETS)

    int_pos = [INT_POS[x] for x in int_x]
    int_lo, int_hi = _bounded_band(int_y, int_err, float(cfg["ylim"][1]))
    axes[1].fill_between(int_pos, int_lo, int_hi, color=mixed_color, alpha=0.12, linewidth=0, zorder=3)
    axes[1].plot(int_pos, int_y, color=mixed_color, marker="o", markersize=6.0, linewidth=2.4, zorder=5)
    enco_pos = [INT_POS[x] for x in enco_x]
    enco_lo, enco_hi = _bounded_band(enco_y, enco_err, float(cfg["ylim"][1]))
    axes[1].fill_between(enco_pos, enco_lo, enco_hi, color=data_color, alpha=0.10, linewidth=0, zorder=2)
    axes[1].plot(enco_pos, enco_y, color=data_color, marker="X", markersize=7.2, linewidth=2.4, linestyle=(0, (2, 2)), zorder=4)
    axes[1].axhline(semantic_plot_value, color=semantic_color, linestyle="--", linewidth=1.5, zorder=1)
    style_axis(axes[1], "Scale Up Int. Data", f"Interventional budget M (fixed N = {fixed_obs_n})", INT_BUDGETS)

    legend_handles = [
        Line2D([0], [0], color=mixed_color, marker="o", markersize=6.0, linewidth=2.4, label=f"{llm_label} (Real names)"),
        Line2D([0], [0], color=data_color, marker="X", markersize=7.2, linewidth=2.4, linestyle=(0, (2, 2)), label="GES / ENCO data-only"),
        Line2D([0], [0], color=semantic_color, linestyle="--", linewidth=1.5, label=f"{cfg['semantic_label']} ({semantic_plot_value:.2f})"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT,
        columnspacing=1.4,
        handlelength=2.0,
    )
    fig.tight_layout(rect=[0.0, 0.12, 1.0, 0.93])
    written = _write_formats(fig, out_dir, basename, formats)
    plt.close(fig)
    return written


def plot_intervention(
    response_summary_csv: Path,
    out_dir: Path,
    basename: str,
    formats: list[str],
    *,
    strict: bool,
    llm_model: str,
    fixed_obs_n: int = 0,
) -> list[Path]:
    return _plot_intervention_side_by_side(
        response_summary_csv,
        out_dir,
        basename,
        formats,
        strict=strict,
        llm_model=llm_model,
        fixed_obs_n=fixed_obs_n,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", choices=["obs", "int", "both"], default=None)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--response-summary-csv", type=Path, default=DEFAULT_RESPONSE_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--basename", default=None)
    parser.add_argument("--formats", nargs="+", default=["pdf", "png", "svg"], choices=["pdf", "png", "svg"])
    parser.add_argument("--llm-model", default="gpt-5.2-pro")
    parser.add_argument(
        "--N",
        "--fixed-obs-n",
        dest="fixed_obs_n",
        type=int,
        default=None,
        help="Observational budget to hold fixed for an interventional sweep. If --sweep is omitted, --N selects --sweep int.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any requested budget is missing for the selected sweep.",
    )
    args = parser.parse_args()
    fixed_obs_n = 0 if args.fixed_obs_n is None else args.fixed_obs_n
    if fixed_obs_n < 0:
        parser.error("--N/--fixed-obs-n must be nonnegative.")
    sweep = args.sweep or ("int" if args.fixed_obs_n is not None else "obs")
    if sweep == "obs" and args.fixed_obs_n is not None:
        parser.error("--N fixes the observational budget for an interventional sweep; use --sweep int/both or omit --sweep.")

    if sweep == "obs":
        basename = args.basename or f"sachs_figure1_obs_sweep_int0_{_model_slug(args.llm_model)}"
        written = plot(
            args.summary_csv,
            args.response_summary_csv,
            args.out_dir,
            basename,
            args.formats,
            strict=args.strict,
            llm_model=args.llm_model,
        )
    elif sweep == "int":
        basename = args.basename or f"sachs_figure1_int_sweep_obs{fixed_obs_n}_enco_{_model_slug(args.llm_model)}"
        written = plot_intervention(
            args.response_summary_csv,
            args.out_dir,
            basename,
            args.formats,
            strict=args.strict,
            llm_model=args.llm_model,
            fixed_obs_n=fixed_obs_n,
        )
    else:
        if args.basename is not None:
            basename = args.basename
        elif fixed_obs_n == 0:
            basename = f"sachs_figure1_obs_int_side_by_side_{_model_slug(args.llm_model)}"
        else:
            basename = f"sachs_figure1_obs_int_side_by_side_obs{fixed_obs_n}_{_model_slug(args.llm_model)}"
        written = plot_combined(
            args.summary_csv,
            args.response_summary_csv,
            args.out_dir,
            basename,
            args.formats,
            strict=args.strict,
            llm_model=args.llm_model,
            fixed_obs_n=fixed_obs_n,
        )
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
