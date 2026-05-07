#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

HF_REPO="${HF_REPO:-mixcausalbench/anonymous-data}"
SOURCE_ROOT="${SOURCE_ROOT:-/tmp/causalmix_v1/benchmark_data}"
DATA_ROOT="${DATA_ROOT:-benchmark_data}"
SPLIT="${SPLIT:-small}"
DATASET="${DATASET:-cancer}"
MODEL="${MODEL:-gpt-5-mini}"
PROVIDER="${PROVIDER:-openai}"
PROMPT_COL="${PROMPT_COL:-prompt_text}"
MAX_ROWS="${MAX_ROWS:-}"
ROWS_PER_CELL="${ROWS_PER_CELL:-1}"
OUT_ROOT="${OUT_ROOT:-experiments/responses_fixed_v1}"
PYTHON="${PYTHON:-python}"
DOWNLOAD="${DOWNLOAD:-0}"
OVERWRITE="${OVERWRITE:-0}"

if [[ -n "${MAX_ROWS}" ]]; then
  ROWS_PER_CELL="${MAX_ROWS}"
fi

log() {
  printf '[fixed-v1-example] %s\n' "$*"
}

require_api_key() {
  case "${PROVIDER}" in
    openai)
      if [[ -z "${OPENAI_API_KEY:-}" ]]; then
        printf '[fixed-v1-example] ERROR: OPENAI_API_KEY is not set.\n' >&2
        exit 1
      fi
      ;;
    gemini)
      if [[ -z "${GOOGLE_API_KEY:-}" && -z "${GEMINI_API_KEY:-}" ]]; then
        printf '[fixed-v1-example] ERROR: GOOGLE_API_KEY or GEMINI_API_KEY is not set.\n' >&2
        exit 1
      fi
      ;;
  esac
}

if [[ "${DOWNLOAD}" == "1" ]]; then
  log "Downloading ${SPLIT} split from ${HF_REPO} into ${SOURCE_ROOT}"
  hf download "${HF_REPO}" \
    --repo-type dataset \
    --local-dir "${SOURCE_ROOT}" \
    --include "graphs/${SPLIT}/**"
fi

SRC_SPLIT="${SOURCE_ROOT}/graphs/${SPLIT}"
DST_SPLIT="${DATA_ROOT}/graphs/${SPLIT}"
if [[ ! -d "${SRC_SPLIT}" ]]; then
  cat >&2 <<EOF
[fixed-v1-example] ERROR: Missing downloaded split: ${SRC_SPLIT}

Download it first:
  hf download ${HF_REPO} --repo-type dataset --local-dir ${SOURCE_ROOT} --include "graphs/${SPLIT}/**"

Or rerun this script with DOWNLOAD=1.
EOF
  exit 1
fi

log "Syncing ${SRC_SPLIT} -> ${DST_SPLIT}"
mkdir -p "${DST_SPLIT}"
if command -v rsync >/dev/null 2>&1; then
  rsync -a "${SRC_SPLIT}/" "${DST_SPLIT}/"
else
  cp -a "${SRC_SPLIT}/." "${DST_SPLIT}/"
fi

INPUT_CSV="${DST_SPLIT}/${DATASET}.csv"
if [[ ! -f "${INPUT_CSV}" ]]; then
  printf '[fixed-v1-example] ERROR: Missing input CSV: %s\n' "${INPUT_CSV}" >&2
  exit 1
fi

if [[ "${ROWS_PER_CELL}" == "all" || "${ROWS_PER_CELL}" == "ALL" || -z "${ROWS_PER_CELL}" ]]; then
  RUN_LABEL="all"
  RUN_CSV="${INPUT_CSV}"
  log "Using full fixed CSV: ${RUN_CSV}"
else
  RUN_LABEL="cells${ROWS_PER_CELL}"
  RUN_CSV="${OUT_ROOT}/example_inputs/${DATASET}_${RUN_LABEL}.csv"
  log "Creating example CSV with up to ${ROWS_PER_CELL} row(s) per benchmark cell: ${RUN_CSV}"
  mkdir -p "$(dirname "${RUN_CSV}")"
  "${PYTHON}" - "${INPUT_CSV}" "${RUN_CSV}" "${ROWS_PER_CELL}" <<'PY'
import csv
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)
src = Path(sys.argv[1])
dst = Path(sys.argv[2])
rows_per_cell = int(sys.argv[3])
cell_keys = [
    "dataset",
    "config_index",
    "benchmark_view",
    "prompt_style",
    "anonymize",
    "obs_per_prompt",
    "int_per_combo",
    "row_order",
    "col_order",
    "wrapper_mode",
    "append_format_hint",
    "reasoning_guidance",
    "hist_mass_keep_frac",
]
counts = defaultdict(int)
selected = []

with src.open("r", encoding="utf-8", newline="") as fin:
    reader = csv.DictReader(fin)
    fieldnames = list(reader.fieldnames or [])
    if not fieldnames:
        raise SystemExit(f"no CSV header found in {src}")
    for row in reader:
        key = tuple(row.get(k, "") for k in cell_keys)
        if counts[key] >= rows_per_cell:
            continue
        selected.append(row)
        counts[key] += 1
    with dst.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
print(
    f"[fixed-v1-example] wrote {len(selected)} row(s) across {len(counts)} cell(s) to {dst}",
    flush=True,
)
PY
fi

MODEL_TAG="$(printf '%s' "${MODEL}" | sed 's/[^A-Za-z0-9._-]/_/g')"
if [[ -z "${MODEL_TAG}" ]]; then
  MODEL_TAG="model"
fi
OUT_CSV="${OUT_ROOT}/${DATASET}/responses_${DATASET}_${MODEL_TAG}_${RUN_LABEL}.csv"
MIXED_SUMMARY_CSV="${OUT_ROOT}/eval_summary_mixed.csv"
CELL_DIR="${OUT_ROOT}/${DATASET}/cells_${MODEL_TAG}_${RUN_LABEL}"
CELL_MANIFEST="${CELL_DIR}/cell_manifest.tsv"
CELL_SUMMARY_CSV="${OUT_ROOT}/cell_summary_${DATASET}_${MODEL_TAG}_${RUN_LABEL}.csv"
CELL_REPORT_CSV="${OUT_ROOT}/cell_report_${DATASET}_${MODEL_TAG}_${RUN_LABEL}.csv"

mkdir -p "$(dirname "${OUT_CSV}")" "$(dirname "${MIXED_SUMMARY_CSV}")" "${CELL_DIR}"
require_api_key

log "Querying ${RUN_CSV}"
QUERY_CMD=(
  "${PYTHON}" -u experiments/query_api.py
  --csv "${RUN_CSV}"
  --prompt-col "${PROMPT_COL}"
  --model "${MODEL}"
  --provider "${PROVIDER}"
  --out-csv "${OUT_CSV}"
)
if [[ "${OVERWRITE}" == "1" ]]; then
  QUERY_CMD+=(--overwrite)
fi
printf '[fixed-v1-example] command:'
printf ' %q' "${QUERY_CMD[@]}"
printf '\n'
"${QUERY_CMD[@]}"

log "Evaluating all queried rows together: ${OUT_CSV}"
"${PYTHON}" experiments/evaluate.py \
  --csv "${OUT_CSV}" \
  --answer-col answer \
  --summary-csv "${MIXED_SUMMARY_CSV}" \
  --write-summary-json

log "Splitting response CSV into matched CausalMix cells"
"${PYTHON}" - "${OUT_CSV}" "${CELL_DIR}" "${CELL_MANIFEST}" <<'PY'
import csv
import re
import sys
from collections import OrderedDict
from pathlib import Path

csv.field_size_limit(sys.maxsize)
src = Path(sys.argv[1])
cell_dir = Path(sys.argv[2])
manifest = Path(sys.argv[3])
cell_dir.mkdir(parents=True, exist_ok=True)

cell_keys = [
    "dataset",
    "config_index",
    "benchmark_view",
    "prompt_style",
    "anonymize",
    "obs_per_prompt",
    "int_per_combo",
    "row_order",
    "col_order",
    "wrapper_mode",
    "append_format_hint",
    "reasoning_guidance",
    "hist_mass_keep_frac",
]

def safe_slug(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "cell"

def semantic_cue(row: dict[str, str]) -> str:
    no_data = row.get("obs_per_prompt", "0") == "0" and row.get("int_per_combo", "0") == "0"
    if no_data:
        return "names_only" if row.get("anonymize") != "1" else "names_only_anonymized"
    return "anonymized" if row.get("anonymize") == "1" else "real-name"

def representation(row: dict[str, str]) -> str:
    no_data = row.get("obs_per_prompt", "0") == "0" and row.get("int_per_combo", "0") == "0"
    if no_data:
        return "none"
    style = row.get("prompt_style", "")
    if style == "matrix":
        return "tabular"
    return style or "unknown"

with src.open("r", encoding="utf-8", newline="") as fin:
    reader = csv.DictReader(fin)
    fieldnames = list(reader.fieldnames or [])
    groups: OrderedDict[tuple[str, ...], list[dict[str, str]]] = OrderedDict()
    examples: dict[tuple[str, ...], dict[str, str]] = {}
    for row in reader:
        key = tuple(row.get(k, "") for k in cell_keys)
        groups.setdefault(key, []).append(row)
        examples.setdefault(key, row)

with manifest.open("w", encoding="utf-8", newline="") as mf:
    writer = csv.DictWriter(
        mf,
        fieldnames=[
            "cell_csv",
            "cell_id",
            "dataset",
            "config_index",
            "semantic_cue",
            "data_representation",
            "benchmark_view",
            "prompt_style",
            "anonymize",
            "obs_per_prompt",
            "int_per_combo",
            "num_rows",
        ],
        delimiter="\t",
    )
    writer.writeheader()
    for key, rows in groups.items():
        ex = examples[key]
        config_index = ex.get("config_index", "na")
        sem = semantic_cue(ex)
        rep = representation(ex)
        cell_id = safe_slug(
            f"cell{config_index}_{sem}_{rep}_obs{ex.get('obs_per_prompt', '')}_int{ex.get('int_per_combo', '')}"
        )
        cell_csv = cell_dir / f"{cell_id}.csv"
        with cell_csv.open("w", encoding="utf-8", newline="") as fout:
            row_writer = csv.DictWriter(fout, fieldnames=fieldnames, extrasaction="ignore")
            row_writer.writeheader()
            row_writer.writerows(rows)
        writer.writerow(
            {
                "cell_csv": str(cell_csv),
                "cell_id": cell_id,
                "dataset": ex.get("dataset", ""),
                "config_index": config_index,
                "semantic_cue": sem,
                "data_representation": rep,
                "benchmark_view": ex.get("benchmark_view", ""),
                "prompt_style": ex.get("prompt_style", ""),
                "anonymize": ex.get("anonymize", ""),
                "obs_per_prompt": ex.get("obs_per_prompt", ""),
                "int_per_combo": ex.get("int_per_combo", ""),
                "num_rows": len(rows),
            }
        )

print(f"[fixed-v1-example] wrote {len(groups)} cell CSV(s) under {cell_dir}", flush=True)
PY

log "Evaluating each matched cell"
rm -f "${CELL_SUMMARY_CSV}" "${CELL_REPORT_CSV}"
tail -n +2 "${CELL_MANIFEST}" | while IFS=$'\t' read -r cell_csv _rest; do
  [[ -n "${cell_csv}" ]] || continue
  log "Cell evaluate: ${cell_csv}"
  "${PYTHON}" experiments/evaluate.py \
    --csv "${cell_csv}" \
    --answer-col answer \
    --summary-csv "${CELL_SUMMARY_CSV}" \
    --summary-columns-only \
    --per-row-out "${cell_csv}.per_row.csv"
done

log "Building compact all-cell report"
"${PYTHON}" - "${CELL_MANIFEST}" "${CELL_SUMMARY_CSV}" "${CELL_REPORT_CSV}" <<'PY'
import csv
import math
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
report_path = Path(sys.argv[3])

def read_csv(path: Path, *, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))

def to_float(raw: str):
    try:
        val = float(raw)
    except Exception:
        return None
    if math.isnan(val):
        return None
    return val

def fmt(raw: str) -> str:
    val = to_float(raw)
    if val is None:
        return ""
    return f"{val:.3f}"

manifest = read_csv(manifest_path, delimiter="\t")
summaries = read_csv(summary_path)
summary_by_path = {
    str(Path(row["response_csv"]).resolve()): row
    for row in summaries
    if row.get("response_csv")
}

rows = []
for meta in manifest:
    summary = summary_by_path.get(str(Path(meta["cell_csv"]).resolve()), {})
    row = {
        "cell_id": meta.get("cell_id", ""),
        "config_index": meta.get("config_index", ""),
        "semantic_cue": meta.get("semantic_cue", ""),
        "data_representation": meta.get("data_representation", ""),
        "obs_per_prompt": meta.get("obs_per_prompt", ""),
        "int_per_combo": meta.get("int_per_combo", ""),
        "rows": summary.get("num_rows", meta.get("num_rows", "")),
        "valid_rows": summary.get("valid_rows", ""),
        "format_rate": summary.get("format_rate", ""),
        "avg_f1": summary.get("avg_f1", ""),
        "avg_shd": summary.get("avg_shd", ""),
        "acyclic_rate": summary.get("acyclic_rate", ""),
        "avg_skeleton_f1": summary.get("avg_skeleton_f1", ""),
    }
    rows.append(row)

fieldnames = [
    "cell_id",
    "config_index",
    "semantic_cue",
    "data_representation",
    "obs_per_prompt",
    "int_per_combo",
    "rows",
    "valid_rows",
    "format_rate",
    "avg_f1",
    "avg_shd",
    "acyclic_rate",
    "avg_skeleton_f1",
]
with report_path.open("w", encoding="utf-8", newline="") as fout:
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

display_cols = [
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
]
print(f"[fixed-v1-example] all-cell report: {report_path}")
headers = [h for h, _ in display_cols]
table = []
for row in rows:
    table.append(
        [
            fmt(row[k]) if k in {"format_rate", "avg_f1", "avg_shd", "acyclic_rate"} else str(row.get(k, ""))
            for _, k in display_cols
        ]
    )
widths = [
    max(len(headers[i]), *(len(r[i]) for r in table)) if table else len(headers[i])
    for i in range(len(headers))
]
print("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
print("  ".join("-" * widths[i] for i in range(len(headers))))
for r in table:
    print("  ".join(r[i].ljust(widths[i]) for i in range(len(headers))))
PY

log "Formatted all-cell performance table"
"${PYTHON}" scripts/print_fixed_v1_cell_report.py "${CELL_REPORT_CSV}"

log "Mixed summary tail: ${MIXED_SUMMARY_CSV}"
tail -n 5 "${MIXED_SUMMARY_CSV}"
