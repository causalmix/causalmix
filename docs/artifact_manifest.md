# Artifact Manifest

## Core Framework

- `benchmark_builder/`
- `experiments/cd_generation/`
- `experiments/generate_prompts.py`
- `experiments/query_api.py`
- `experiments/evaluate.py`
- `scripts/run_benchmark.py`
- `scripts/run_paper_slice.py`

## Paper Configs

- `paper_slices/sachs_main.json`
- `paper_slices/sachs_full_grid.json`
- `paper_slices/sachs_budget_grid.json`
- `paper_slices/sachs_llm_baselines_obs1000.json`
- `experiments/configs/mv_six_graph_semantic_floor.json`
- `benchmark_specs/reference_suite.json`
- `benchmark_specs/smoke_suite.json`

## Graph Assets

- `causal_graphs/real_data/small_graphs/*.bif`
- `causal_graphs/real_data/large_graphs/*.bif`

## Generated Benchmark Assets

- `benchmark_data/graphs/small/*.csv`
- `benchmark_data/graphs/small/*.manifest.json`
- `benchmark_data/graphs/synthetic/*.csv`
- `benchmark_data/graphs/synthetic/*.manifest.json`
- `benchmark_data/summaries/*`

## Lightweight Result Artifacts

- `benchmark_runs/*/evaluation_summary.csv`
- `benchmark_runs/*/consensus_summary.csv`
- `benchmark_runs/*/contamination_audit.csv`
- `experiments/out/micad_paper/*.csv`
- `experiments/out/micad_paper/tables/*.tex`
- `experiments/out/micad_paper/figures/*`

## Intentionally Omitted

- `benchmark_data/graphs/large/`: regenerable large prompt CSVs.
- `experiments/responses*/`: raw API/model outputs.
- `experiments/checkpoints/`: trained checkpoints and adapters.
- `experiments/data/`: generated training JSONL/CSV data.
- `wandb/`, `logs/`, and local caches.
