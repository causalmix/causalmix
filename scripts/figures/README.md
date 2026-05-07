# Figure Scripts

Use `scripts/plot_figures.py` as the top-level entrypoint for paper and
diagnostic plotting. The older scripts remain runnable directly, but new
commands should go through the dispatcher so figure workflows have one obvious
front door.

## Commands

```bash
python3 scripts/plot_figures.py sachs collect
python3 scripts/plot_figures.py sachs figure1 --sweep int
python3 scripts/plot_figures.py sachs figure2

python3 scripts/plot_figures.py micad collect
python3 scripts/plot_figures.py micad valid-rate-tables
python3 scripts/plot_figures.py micad paper
python3 scripts/plot_figures.py micad semantic-heatmap

python3 scripts/plot_figures.py qwen3 maintext
python3 scripts/plot_figures.py qwen3 ladder
python3 scripts/plot_figures.py qwen3 data-use-gain
python3 scripts/plot_figures.py qwen3 budget-map
python3 scripts/plot_figures.py qwen3 diagnostics

python3 scripts/plot_figures.py dataset composition
python3 scripts/plot_figures.py audit llm-cd
```

Run `python3 scripts/plot_figures.py --list` for the current command map. Any
extra arguments are forwarded to the underlying script, so existing flags still
work.

## Output Convention

- `benchmark_runs/`: run-specific benchmark artifacts.
- `outputs/figures/`: regenerated analysis and diagnostic figures.
- `paper_figures/`: curated final figures copied into manuscripts.

The current legacy plotting files that were removed from the active script
surface were scratch or superseded workflows:

- `scripts/plot_micad_main_results.py`
- `scripts/rank_models.py`
- `scripts/clean_summary.ipynb`
- `notebooks/collect_micad_eval_results.ipynb`
- `experiments/sachs_paper_plots_tables.ipynb`

