# Reproducibility Guide

This guide maps the paper experiments to repository commands. Commands assume
they are run from the repository root.

## Environment

```bash
conda create -n causalmix python=3.12 -y
conda activate causalmix
conda install -c conda-forge graphviz -y
pip install -r requirements.txt
```

API-backed model calls require the corresponding environment variable:

- `OPENAI_API_KEY` for OpenAI models.
- `GOOGLE_API_KEY` or `GEMINI_API_KEY` for Gemini models.

Local model runs require local checkpoint paths or Hugging Face model ids.

## Fast Checks

```bash
python -m unittest \
  tests.test_benchmark_spec \
  tests.test_paper_slices \
  tests.test_prompt_anonymization
```

Use dry-runs before expensive runs:

```bash
python scripts/run_paper_slice.py --config paper_slices/sachs_main.json --dry-run
scripts/run-benchmark --config benchmark_specs/smoke_suite.json --dry-run
```

## Main Paper Slices

Canonical Sachs attribution slice:

```bash
python scripts/run_paper_slice.py --config paper_slices/sachs_main.json
```

Full Sachs grid and six-graph semantic-floor control:

```bash
bash scripts/run_micad_paper_required.sh
```

The required runner expands to:

- `paper_slices/sachs_full_grid.json`
- `experiments/configs/mv_six_graph_semantic_floor.json`

These configs cover names-only, real-name, anonymized, summary, matrix, and
matched baseline cells used by the paper.

## Reusable Benchmark Suites

Build only:

```bash
scripts/build-benchmark --config benchmark_specs/reference_suite.json
```

Run all configured steps:

```bash
scripts/run-benchmark --config benchmark_specs/reference_suite.json
```

Summarize an existing run:

```bash
scripts/summarize-benchmark --config benchmark_specs/reference_suite.json
```

## Classical Baselines

Run PC or GES on observational data:

```bash
python scripts/run_classical.py \
  --method PC \
  --graph_files causal_graphs/real_data/small_graphs/sachs.bif \
  --sample_size_obs 1000 \
  --seed 42
```

Run ENCO on matched observational plus interventional data:

```bash
python experiments/run_exported_graphs.py \
  --graph_files causal_graphs/real_data/small_graphs/sachs.bif \
  --sample_size_obs 1000 \
  --sample_size_inters 50 \
  --max_inters -1 \
  --seed 42
```

## Prompt/API Evaluation

Generate prompts for one graph:

```bash
python experiments/generate_prompts.py \
  --bif-file causal_graphs/real_data/small_graphs/sachs.bif \
  --num-prompts 5 \
  --obs-per-prompt 1000 \
  --int-per-combo 50 \
  --prompt-style summary \
  --out-dir experiments/prompts/sachs
```

Query a prompt CSV:

```bash
python experiments/query_api.py \
  --csv experiments/prompts/sachs/prompts_obs1000_int50.csv \
  --model gpt-5-mini \
  --provider openai \
  --prompt-col prompt_text \
  --out-csv experiments/responses/sachs/predictions_obs1000_int50.csv
```

Score a prediction CSV:

```bash
python experiments/evaluate.py \
  --csv experiments/responses/sachs/predictions_obs1000_int50.csv
```

## Paper Tables and Figures

Paper-ready summaries are bundled under `experiments/out/micad_paper/`.
Regenerate them after rerunning raw model outputs with:

```bash
python scripts/collect_micad_paper_results.py
python scripts/plot_micad_paper_figures.py
python scripts/build_sachs_bootstrap_tables.py
```

The plotting scripts default to `paper_figures/` in this anonymized repo.

## Post-Training Data

Generate CausalMix prompt/answer CSVs for SFT/GRPO data:

```bash
python experiments/generate_prompt_answer_csv.py \
  --config-file experiments/configs/grpo_source_v4_mixed.json \
  --output-csv experiments/data/grpo_source_v4_mixed_train.csv
```

Convert CSV rows into chat JSONL:

```bash
python experiments/generate_reasoning.py \
  --output experiments/data/format_sft_stages_v4_mixed.jsonl \
  --csv experiments/data/grpo_source_v4_mixed_train.csv:causalmix_train \
  --prompt-col prompt_text \
  --answer-col answer \
  --reasoning-target stages \
  --wrapper-mode chat \
  --seed 42
```

The repository does not bundle model checkpoints. Checkpoint-producing training
runs should write under `experiments/checkpoints/`, which is ignored by git.

