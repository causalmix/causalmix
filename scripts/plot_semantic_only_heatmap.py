#!/usr/bin/env python3
"""Plot semantic-only MICAD performance across graphs and models.

This script creates the first Results-section heatmap for the names_only
condition, showing directed-edge F1. By default it reads
the selected best-valid-rate prompt configs from
``experiments/out/best_prompt_configs_by_valid_rate.csv``.

  experiments/out/micad_paper/semantic_only_heatmap_data.csv
  experiments/out/micad_paper/figures/semantic_only_heatmap.{pdf,png}

Use ``--model-set top5`` for the main-text variant that keeps
the five models with complete valid names-only coverage across the plotted
graphs, ranked by mean names-only F1.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from plot_style import (
    CELL_FONT,
    COLORBAR_LABEL_FONT,
    COLORBAR_TICK_FONT,
    COMPACT_ANNOTATION_FONT,
    COMPACT_TICK_FONT,
    COMPACT_TITLE_FONT,
    SMALL_FONT,
    SUPTITLE_FONT,
    TICK_FONT,
    TITLE_FONT,
    TITLE_WEIGHT,
    apply_paper_style,
    ensure_mpl_config,
)

ensure_mpl_config()

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_FIGURES_DIR = REPO_ROOT / "paper_figures"

GRAPH_ORDER = ["cancer", "earthquake", "asia", "sachs"]
GRAPH_LABELS = {
    "cancer": "Cancer",
    "earthquake": "Earthquake",
    "asia": "Asia",
    "sachs": "Sachs",
}

MODEL_ORDER = [
    "GPT-5 Mini",
    "GPT-5.2 Pro",
    "Qwen3-4B",
    "Qwen3-30B-A3B",
    "Qwen2.5-7B",
    "Qwen2.5-14B",
    "Qwen2.5-72B",
    "Llama-3.1-8B",
    "Llama-3.1-8B-Inst.",
    "Llama-3.1-70B",
]

FAMILY_BOUNDARIES = [1.5, 3.5, 6.5]

MICAD_SEMANTIC_CMAP_COLORS = [
    (0.00, "#FCFAFF"),  # sembg!28: near-white low end
    (0.20, "#F2EAFE"),  # sembg: semantic-only panel fill
    (0.50, "#AD89D4"),  # semantic-only accent; separates Sachs mid values
    (1.00, "#3C1858"),  # semantic-only ink for high F1
]

MODEL_AXIS_LABELS = {
    "GPT-5.2 Pro": "GPT-5.2\nPro",
    "GPT-5 Mini": "GPT-5\nMini",
    "Qwen2.5-72B": "Qwen2.5\n72B",
    "Qwen2.5-14B": "Qwen2.5\n14B",
    "Qwen2.5-7B": "Qwen2.5\n7B",
    "Qwen3-30B-A3B": "Qwen3\n30B-A3B",
    "Qwen3-4B": "Qwen3\n4B",
    "Llama-3.1-70B": "Llama-3.1\n70B",
    "Llama-3.1-8B": "Llama-3.1\n8B",
    "Llama-3.1-8B-Inst.": "Llama-3.1\n8B-Inst.",
}

MODEL_AXIS_LABELS_HALF = {
    "GPT-5.2 Pro": "GPT-5.2\nPro",
    "GPT-5 Mini": "GPT-5\nMini",
    "Qwen2.5-72B": "Qwen\n72B",
    "Qwen2.5-14B": "Qwen\n14B",
    "Qwen2.5-7B": "Qwen\n7B",
}


MODEL_DISPLAY_BY_RAW = {
    "gpt-5-mini": "GPT-5 Mini",
    "gpt-5.2-pro": "GPT-5.2 Pro",
    "Qwen3-4B-Thinking-2507": "Qwen3-4B",
    "Qwen3-30B-A3B-Thinking-2507": "Qwen3-30B-A3B",
    "Qwen2.5-7B-Instruct-1M": "Qwen2.5-7B",
    "Qwen2.5-14B-Instruct-1M": "Qwen2.5-14B",
    "Qwen2.5-72B-Instruct-AWQ": "Qwen2.5-72B",
    "Meta-Llama-3.1-8B": "Llama-3.1-8B",
    "Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B-Inst.",
    "Llama-3.1-70B-Instruct": "Llama-3.1-70B",
    "meta-llama/Meta-Llama-3.1-8B": "Llama-3.1-8B",
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B-Inst.",
    "meta-llama/Llama-3.1-70B-Instruct": "Llama-3.1-70B",
    "Qwen/Qwen3-4B-Thinking-2507": "Qwen3-4B",
    "Qwen/Qwen3-30B-A3B-Thinking-2507": "Qwen3-30B-A3B",
    "Qwen/Qwen2.5-7B-Instruct-1M": "Qwen2.5-7B",
    "Qwen/Qwen2.5-14B-Instruct-1M": "Qwen2.5-14B",
    "Qwen/Qwen2.5-72B-Instruct-AWQ": "Qwen2.5-72B",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=Path("experiments/out/micad_paper"),
        help="Directory for derived plot data.",
    )
    parser.add_argument(
        "--best-configs-csv",
        type=Path,
        default=Path("experiments/out/best_prompt_configs_by_valid_rate.csv"),
        help="CSV produced by scripts/collect_best_prompt_configs.py.",
    )
    parser.add_argument(
        "--responses-root",
        type=Path,
        default=Path("scripts/responses"),
        help="Legacy root containing per-graph eval_summary.csv files; used only with --use-eval-summaries.",
    )
    parser.add_argument(
        "--use-eval-summaries",
        action="store_true",
        help="Use legacy per-graph eval_summary.csv files instead of --best-configs-csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Figure output directory. Defaults to paper_figures/.",
    )
    parser.add_argument(
        "--data-out",
        type=Path,
        default=None,
        help="Long-form plot-data CSV. Defaults to <paper-dir>/semantic_only_heatmap_data.csv.",
    )
    parser.add_argument(
        "--formats",
        nargs="*",
        default=["pdf"],
        choices=["pdf", "png", "svg"],
        help="Figure formats to write.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=MODEL_ORDER,
        help="Model display names to include as heatmap columns.",
    )
    parser.add_argument(
        "--model-set",
        choices=["all", "top5"],
        default="top5",
        help=(
            "Model subset to plot. 'top5' keeps the five models "
            "with valid_rows == num_rows > 0 on every plotted graph, ranked by "
            "mean names-only F1."
        ),
    )
    parser.add_argument(
        "--model-order",
        choices=["performance", "paper"],
        default="performance",
        help="Column order. 'performance' sorts by mean semantic-only F1 across plotted graphs.",
    )
    parser.add_argument(
        "--graphs",
        nargs="*",
        default=GRAPH_ORDER,
        help="Graphs to include as heatmap rows.",
    )
    parser.add_argument(
        "--stem",
        default=None,
        help=(
            "Output filename stem. Defaults to semantic_only_heatmap for top5 "
            "and semantic_only_heatmap_all for --model-set all."
        ),
    )
    parser.add_argument(
        "--show-title",
        action="store_true",
        help="Add an in-figure title. Omit for paper-ready caption-driven figures.",
    )
    parser.add_argument(
        "--size-preset",
        choices=["full", "half"],
        default=None,
        help=(
            "Figure sizing preset. Defaults to 'half' for the top-5 main-text "
            "figure and 'full' for the all-model appendix figure."
        ),
    )
    parser.add_argument(
        "--transpose",
        action="store_true",
        help="Transpose the heatmap so models are rows and graphs are columns.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path
    repo_relative = REPO_ROOT / path
    return repo_relative if repo_relative.exists() or not path.parent.exists() else path


def configure_style() -> None:
    apply_paper_style(mpl)


def normalize_model_display(model: object) -> str:
    raw = "" if pd.isna(model) else str(model).strip()
    if raw in MODEL_DISPLAY_BY_RAW:
        return MODEL_DISPLAY_BY_RAW[raw]
    basename = raw.split("/")[-1]
    if basename in MODEL_DISPLAY_BY_RAW:
        return MODEL_DISPLAY_BY_RAW[basename]
    return raw


def read_response_summaries(responses_root: Path, graphs: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for graph in graphs:
        path = responses_root / graph / "eval_summary.csv"
        if not path.exists():
            print(f"[warn] Missing eval summary for graph {graph!r}: {path}")
            continue
        frame = pd.read_csv(path)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No per-graph eval_summary.csv files found under {responses_root}")
    df = pd.concat(frames, ignore_index=True)
    required = {
        "response_csv",
        "dataset",
        "model",
        "prompt_style",
        "avg_f1",
        "avg_shd",
        "var_f1_sd",
        "var_shd_sd",
        "valid_rows",
        "num_rows",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Response summaries under {responses_root} missing required columns: {missing}")
    return df


def semantic_only_candidates(df: pd.DataFrame, graphs: list[str], models: list[str]) -> pd.DataFrame:
    out = df[(df["dataset"].isin(graphs)) & (df["prompt_style"].eq("names_only"))].copy()
    out["method_display"] = out["model"].map(normalize_model_display)
    out = out[out["method_display"].isin(models)].copy()

    rename = {
        "dataset": "graph",
        "avg_f1": "mean_f1",
        "avg_shd": "mean_shd",
        "var_f1_sd": "std_f1",
        "var_shd_sd": "std_shd",
        "num_rows": "n_rows",
        "response_csv": "path",
    }
    out = out.rename(columns=rename)
    for col in ["mean_f1", "mean_shd", "std_f1", "std_shd", "valid_rows", "n_rows"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["valid_rate"] = out["valid_rows"] / out["n_rows"].replace(0, np.nan)
    out["uses_wrapchat_fmthint"] = out["path"].astype(str).str.contains("wrapchat_fmthint", regex=False)
    out["selected_config"] = np.where(out["uses_wrapchat_fmthint"], "wrapchat_fmthint", "no_wrapchat_fmthint")
    out["semantic"] = "names_only"
    out["format"] = "names_only"
    out["condition"] = "names_only"
    out["source_kind"] = "eval_summary_valid_rate_selection"
    out["variant"] = out["path"].map(lambda p: Path(str(p)).name)
    out["is_data_only"] = False
    out["is_llm_model"] = True
    out["config_tie_order"] = out["uses_wrapchat_fmthint"].astype(int)
    return out


def semantic_only_rows(df: pd.DataFrame, graphs: list[str], models: list[str]) -> pd.DataFrame:
    out = semantic_only_candidates(df, graphs, models)

    # Select the prompt wrapper variant by parsed-output valid rate. If validity
    # ties, prefer the non-wrapchat_fmthint prompt to avoid choosing by score.
    out = (
        out.sort_values(
            ["graph", "method_display", "valid_rate", "valid_rows", "n_rows", "config_tie_order", "variant"],
            ascending=[True, True, False, False, False, True, True],
        )
        .drop_duplicates(["graph", "method_display"], keep="first")
        .copy()
    )
    out["graph_label"] = out["graph"].map(GRAPH_LABELS).fillna(out["graph"])
    out["model_order"] = out["method_display"].map({model: idx for idx, model in enumerate(models)})
    out["graph_order"] = out["graph"].map({graph: idx for idx, graph in enumerate(graphs)})
    return out.sort_values(["graph_order", "model_order"]).reset_index(drop=True)


def read_best_configs(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Best-config CSV not found: {path}. "
            "Generate it first with: python scripts/collect_best_prompt_configs.py"
        )
    df = pd.read_csv(path)
    required = {
        "graph",
        "model",
        "obs_n",
        "int_n",
        "prompt_style",
        "anonymize",
        "valid_rate",
        "avg_f1",
        "avg_shd",
        "valid_rows",
        "num_rows",
        "prompt_config_key",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Best-config CSV {path} missing required columns: {missing}")
    return df


def semantic_only_rows_from_best_configs(df: pd.DataFrame, graphs: list[str], models: list[str]) -> pd.DataFrame:
    out = df[
        df["graph"].isin(graphs)
        & df["prompt_style"].eq("names_only")
        & pd.to_numeric(df["obs_n"], errors="coerce").eq(0)
        & pd.to_numeric(df["int_n"], errors="coerce").eq(0)
        & pd.to_numeric(df["anonymize"], errors="coerce").fillna(0).eq(0)
    ].copy()
    out["method_display"] = out["model"].map(normalize_model_display)
    out = out[out["method_display"].isin(models)].copy()

    rename = {
        "avg_f1": "mean_f1",
        "avg_shd": "mean_shd",
        "num_rows": "n_rows",
        "response_csv": "path",
        "prompt_config_key": "selected_config",
    }
    out = out.rename(columns=rename)
    for col in ["mean_f1", "mean_shd", "valid_rate", "valid_rows", "n_rows"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "path" not in out.columns:
        out["path"] = ""
    if "response_basename" in out.columns:
        out["variant"] = out["response_basename"]
    else:
        out["variant"] = out["selected_config"]
    out["semantic"] = "names_only"
    out["format"] = "names_only"
    out["condition"] = "names_only"
    out["source_kind"] = "best_prompt_configs_by_valid_rate"
    out["is_data_only"] = False
    out["is_llm_model"] = True

    # The input CSV should already have one selected row per
    # graph/model/obs/int/style/anonymize group. This final sort/drop makes the
    # plotting script robust to accidental duplicates.
    out = (
        out.sort_values(
            ["graph", "method_display", "valid_rate", "mean_f1", "valid_rows", "variant"],
            ascending=[True, True, False, False, False, True],
            na_position="last",
        )
        .drop_duplicates(["graph", "method_display"], keep="first")
        .copy()
    )
    out["graph_label"] = out["graph"].map(GRAPH_LABELS).fillna(out["graph"])
    out["model_order"] = out["method_display"].map({model: idx for idx, model in enumerate(models)})
    out["graph_order"] = out["graph"].map({graph: idx for idx, graph in enumerate(graphs)})
    return out.sort_values(["graph_order", "model_order"]).reset_index(drop=True)


def order_models_by_performance(rows: pd.DataFrame, models: list[str]) -> list[str]:
    if rows.empty:
        return models
    paper_order = {model: idx for idx, model in enumerate(models)}
    index = pd.MultiIndex.from_product([rows["graph"].dropna().unique(), models], names=["graph", "method_display"])
    complete = rows.set_index(["graph", "method_display"]).reindex(index).reset_index()
    complete["mean_f1_for_order"] = pd.to_numeric(complete["mean_f1"], errors="coerce").fillna(0.0)
    scores = (
        complete
        .groupby("method_display", dropna=False)
        .agg(
            model_mean_f1=("mean_f1_for_order", "mean"),
            valid_cells=("mean_f1", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        )
        .reset_index()
    )
    scores["_paper_order"] = scores["method_display"].map(paper_order).fillna(10_000)
    scores["_score_sort"] = scores["model_mean_f1"].fillna(-1.0)
    ranked = scores.sort_values(
        ["_score_sort", "valid_cells", "_paper_order", "method_display"],
        ascending=[False, False, True, True],
    )["method_display"].tolist()
    missing = [model for model in models if model not in ranked]
    return ranked + missing


def select_complete_valid_top_models(rows: pd.DataFrame, graphs: list[str], models: list[str], top_k: int = 5) -> list[str]:
    if rows.empty:
        raise ValueError("No names-only rows are available for complete-valid model selection.")

    paper_order = {model: idx for idx, model in enumerate(models)}
    index = pd.MultiIndex.from_product([graphs, models], names=["graph", "method_display"])
    complete = rows.set_index(["graph", "method_display"]).reindex(index).reset_index()

    complete["mean_f1_for_order"] = pd.to_numeric(complete["mean_f1"], errors="coerce")
    complete["valid_rows_for_filter"] = pd.to_numeric(complete["valid_rows"], errors="coerce")
    complete["n_rows_for_filter"] = pd.to_numeric(complete["n_rows"], errors="coerce")
    complete["complete_valid_cell"] = (
        complete["valid_rows_for_filter"].notna()
        & complete["n_rows_for_filter"].notna()
        & complete["n_rows_for_filter"].gt(0)
        & complete["valid_rows_for_filter"].eq(complete["n_rows_for_filter"])
    )

    scores = (
        complete
        .groupby("method_display", dropna=False)
        .agg(
            complete_valid_graphs=("complete_valid_cell", "sum"),
            model_mean_f1=("mean_f1_for_order", "mean"),
        )
        .reset_index()
    )
    scores = scores[scores["complete_valid_graphs"].eq(len(graphs))].copy()
    if scores.empty:
        raise ValueError(
            "No models have complete valid names-only coverage across "
            f"{', '.join(graphs)}."
        )

    scores["_paper_order"] = scores["method_display"].map(paper_order).fillna(10_000)
    ranked = scores.sort_values(
        ["model_mean_f1", "_paper_order", "method_display"],
        ascending=[False, True, True],
    )["method_display"].head(top_k).tolist()
    if len(ranked) < top_k:
        print(
            f"[warn] Only {len(ranked)} models have complete valid names-only coverage "
            f"across {', '.join(graphs)}."
        )
    return ranked


def complete_grid(rows: pd.DataFrame, graphs: list[str], models: list[str]) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([graphs, models], names=["graph", "method_display"])
    grid = rows.set_index(["graph", "method_display"]).reindex(index).reset_index()
    grid["graph_label"] = grid["graph"].map(GRAPH_LABELS).fillna(grid["graph"])
    grid["model_order"] = grid["method_display"].map({model: idx for idx, model in enumerate(models)})
    grid["graph_order"] = grid["graph"].map({graph: idx for idx, graph in enumerate(graphs)})
    return grid.sort_values(["graph_order", "model_order"]).reset_index(drop=True)


def build_matrices(
    grid: pd.DataFrame,
    graphs: list[str],
    models: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f1 = np.full((len(graphs), len(models)), np.nan)
    shd = np.full((len(graphs), len(models)), np.nan)
    valid = np.full((len(graphs), len(models)), np.nan)
    total = np.full((len(graphs), len(models)), np.nan)
    for row in grid.itertuples(index=False):
        i = graphs.index(row.graph)
        j = models.index(row.method_display)
        f1[i, j] = row.mean_f1 if pd.notna(row.mean_f1) else np.nan
        shd[i, j] = row.mean_shd if pd.notna(row.mean_shd) else np.nan
        valid[i, j] = row.valid_rows if pd.notna(row.valid_rows) else np.nan
        total[i, j] = row.n_rows if pd.notna(row.n_rows) else np.nan
    return f1, shd, valid, total


def format_f1(value: float) -> str:
    return f"{value:.2f}"


def format_shd(value: float) -> str:
    rounded = round(float(value))
    return str(rounded) if np.isclose(value, rounded, atol=0.05) else f"{value:.1f}"


def get_model_family(model: str) -> str:
    if model.startswith("GPT"):
        return "GPT"
    if model.startswith("Qwen3"):
        return "Qwen3"
    if model.startswith("Qwen2.5"):
        return "Qwen2.5"
    if model.startswith("Llama"):
        return "Llama-3.1"
    return model


def build_best_mask(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """Return boolean mask marking the best value(s) in each row."""
    mask = np.zeros_like(values, dtype=bool)
    for i in range(values.shape[0]):
        row = values[i]
        if not np.any(np.isfinite(row)):
            continue
        best = np.nanmax(row) if higher_is_better else np.nanmin(row)
        mask[i] = np.isclose(row, best, rtol=1e-6, atol=1e-9) & np.isfinite(row)
    return mask


def add_family_brackets(
    ax: plt.Axes,
    models: list[str],
    fontsize: float,
    bracket_y: float = 1.12,
    label_y: float = 1.20,
) -> None:
    """Draw family-group brackets and italic labels above the x-axis tick labels."""
    families = [get_model_family(m) for m in models]
    groups: list[tuple[str, int, int]] = []
    cur_family, cur_start = families[0], 0
    for j, fam in enumerate(families[1:], 1):
        if fam != cur_family:
            groups.append((cur_family, cur_start, j - 1))
            cur_family, cur_start = fam, j
    groups.append((cur_family, cur_start, len(models) - 1))

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for family, start, end in groups:
        mid = (start + end) / 2
        x0, x1 = start - 0.38, end + 0.38
        # Horizontal bracket line
        ax.plot([x0, x1], [bracket_y, bracket_y],
                transform=trans, color="#444444", lw=0.85, clip_on=False,
                solid_capstyle="butt")
        # End serifs
        for x in (x0, x1):
            ax.plot([x, x], [bracket_y - 0.025, bracket_y],
                    transform=trans, color="#444444", lw=0.85, clip_on=False)
        # Family label
        ax.text(mid, label_y, family,
                ha="center", va="bottom", transform=trans,
                fontsize=fontsize, fontstyle="italic", color="#222222", clip_on=False)


def annotate_cells(
    ax: plt.Axes,
    values: np.ndarray,
    valid: np.ndarray,
    total: np.ndarray,
    fontsize: float,
    value_formatter,
    white_text_for,
    best_mask: np.ndarray | None = None,
) -> None:
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            v = valid[i, j]
            n = total[i, j]
            is_best = best_mask is not None and bool(best_mask[i, j])
            has_partial = np.isfinite(v) and np.isfinite(n) and v < n
            if np.isfinite(value):
                text_color = "white" if white_text_for(value) else "#111111"
                fw = "bold" if is_best else "normal"
                y_main = i - 0.10 if has_partial else i
                ax.text(j, y_main, value_formatter(value),
                        ha="center", va="center", color=text_color,
                        fontsize=fontsize, fontweight=fw)
                if has_partial:
                    ax.text(j, i + 0.30, f"{int(v)}/{int(n)}",
                            ha="center", va="center", color=text_color,
                            fontsize=fontsize * 0.72, alpha=0.78)
            else:
                label = "—"  # em dash
                if np.isfinite(v) and np.isfinite(n):
                    label = f"{int(v)}/{int(n)}"
                ax.text(j, i, label, ha="center", va="center",
                        color="#999999", fontsize=fontsize)


def plot_heatmap(
    grid: pd.DataFrame,
    graphs: list[str],
    models: list[str],
    show_title: bool,
    show_family_boundaries: bool,
    transpose: bool,
    size_preset: str,
    stack_panels: bool,
) -> plt.Figure:
    f1, _shd, valid, total = build_matrices(grid, graphs, models)
    if transpose:
        f1, valid, total = f1.T, valid.T, total.T

    masked = np.ma.masked_invalid(f1)

    f1_cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "micad_semantic", MICAD_SEMANTIC_CMAP_COLORS)
    f1_cmap.set_bad("#e4e4e4")

    # Per-row best-value masks (used for bold annotation)
    f1_best = build_best_mask(f1, higher_is_better=True)

    # Figure sizing
    if transpose:
        fig_size = (6.7, 3.65 if show_title else 3.45)
    elif size_preset == "half":
        fig_size = (3.35, 1.95 if show_title else 1.75)
    elif len(models) > 5:
        fig_size = (11.2, 2.85 if show_title else 2.95)
    else:
        fig_size = (6.7, 2.45 if show_title else 2.25)

    fig, ax = plt.subplots(figsize=fig_size, constrained_layout=True)

    is_half_notrans = size_preset == "half" and not transpose
    title_fs = COMPACT_TITLE_FONT if is_half_notrans else TITLE_FONT
    cell_fs = COMPACT_ANNOTATION_FONT if is_half_notrans else CELL_FONT

    image = ax.imshow(masked, cmap=f1_cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_title("F1", fontsize=title_fs, pad=4.5, fontweight="normal")

    # ── Axis labels and ticks ─────────────────────────────────────
    if transpose:
        ax.set_xticks(np.arange(len(graphs)))
        ax.set_xticklabels([GRAPH_LABELS.get(g, g) for g in graphs],
                           rotation=25, ha="right")
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(models)
        ax.set_ylabel("Model", labelpad=4)
    else:
        ax.set_xticks(np.arange(len(models)))
        model_labels = MODEL_AXIS_LABELS_HALF if is_half_notrans else MODEL_AXIS_LABELS
        ax.set_xticklabels(
            [model_labels.get(m, m) for m in models],
            rotation=0, ha="center")
        ax.set_yticks(np.arange(len(graphs)))
        ax.set_yticklabels([GRAPH_LABELS.get(g, g) for g in graphs])

    if is_half_notrans:
        ax.tick_params(axis="x", labelsize=7.0, pad=2, length=0)
        ax.tick_params(axis="y", labelsize=COMPACT_TICK_FONT, pad=2, length=0)
        ax.yaxis.label.set_size(COMPACT_TICK_FONT)
    else:
        ax.tick_params(axis="x", labelsize=TICK_FONT, pad=3, length=0)
        ax.tick_params(axis="y", labelsize=TICK_FONT, pad=2, length=0)

    # ── Cell grid lines ───────────────────────────────────────────
    ax.set_xticks(np.arange(-0.5, f1.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, f1.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0, zorder=2)
    ax.tick_params(which="minor", bottom=False, left=False, length=0)

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
        spine.set_color("#333333")

    # ── Hard family-boundary lines (all-models variant) ───────────
    if show_family_boundaries and not transpose:
        for boundary in FAMILY_BOUNDARIES:
            if boundary < len(models) - 0.5:
                ax.axvline(boundary, color="#444444", linewidth=1.0, zorder=3)

    # ── Cell annotations ──────────────────────────────────────────
    annotate_cells(ax, f1, valid, total,
                   fontsize=cell_fs, value_formatter=format_f1,
                   white_text_for=lambda v: v >= 0.62, best_mask=f1_best)

    # ── Colorbar ──────────────────────────────────────────────────
    cbar = fig.colorbar(image, ax=ax, fraction=0.028, pad=0.022, aspect=20)
    cbar.set_label("Directed-edge F1",
                   fontsize=COLORBAR_LABEL_FONT if not is_half_notrans else COMPACT_TITLE_FONT,
                   labelpad=4)
    cbar.ax.tick_params(labelsize=COLORBAR_TICK_FONT if not is_half_notrans else COMPACT_TICK_FONT,
                        length=2.5, pad=2)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    if show_title:
        fig.suptitle(
            "Semantic-only recovery from variable names alone",
            fontsize=SMALL_FONT if is_half_notrans else SUPTITLE_FONT,
            fontweight="normal",
            y=0.92 if is_half_notrans else 0.905,
        )

    return fig


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, formats: Iterable[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path)
        print(f"[write] {path}")


def main() -> None:
    args = parse_args()
    configure_style()

    paper_dir = resolve_path(args.paper_dir)
    best_configs_csv = resolve_path(args.best_configs_csv)
    responses_root = resolve_path(args.responses_root)
    out_dir = resolve_path(args.out_dir) if args.out_dir else PAPER_FIGURES_DIR
    data_out = resolve_path(args.data_out) if args.data_out else paper_dir / "semantic_only_heatmap_data.csv"
    figure_stem = args.stem or ("semantic_only_heatmap_all" if args.model_set == "all" else "semantic_only_heatmap")
    size_preset = args.size_preset or ("full" if args.model_set == "all" else "half")

    graphs = [graph.lower() for graph in args.graphs]
    unknown_graphs = sorted(set(graphs) - set(GRAPH_ORDER))
    if unknown_graphs:
        raise ValueError(f"Unknown graph(s): {unknown_graphs}. Supported: {GRAPH_ORDER}")

    if args.use_eval_summaries:
        df = read_response_summaries(responses_root, graphs)
        rows = semantic_only_rows(df, graphs, args.models)
    else:
        df = read_best_configs(best_configs_csv)
        rows = semantic_only_rows_from_best_configs(df, graphs, args.models)

    models = args.models
    if args.model_set == "top5":
        models = select_complete_valid_top_models(rows, graphs, args.models, top_k=5)
        print("[info] Complete-valid top-5 model order by mean names-only F1: " + ", ".join(models))
    elif args.model_order == "performance":
        models = order_models_by_performance(rows, args.models)
        print("[info] Model order by mean F1: " + ", ".join(models))

    grid = complete_grid(rows, graphs, models)

    data_out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(data_out, index=False)
    print(f"[write] {data_out}")

    missing = grid["mean_f1"].isna().sum()
    if missing:
        print(f"[warn] {missing} graph/model cells have no valid F1 and are shown as gray cells.")

    fig = plot_heatmap(
        grid,
        graphs,
        models,
        args.show_title,
        show_family_boundaries=args.model_set == "all" and args.model_order == "paper",
        transpose=args.transpose,
        size_preset=size_preset,
        stack_panels=args.model_set == "all",
    )
    save_figure(fig, out_dir, figure_stem, args.formats)
    plt.close(fig)


if __name__ == "__main__":
    main()
