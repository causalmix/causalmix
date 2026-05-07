# CausalMix

CausalMix is a benchmark framework for Hybrid causal discovery
(HYBRID-CD): recovering a causal graph when a method may use both semantic side
information, such as variable names, and numerical evidence, such as
observational and interventional samples.

The repository is packaged for anonymous review. It contains the benchmark
generator, prompt renderers, model/baseline runners, scoring code, paper-slice
configs, bundled public graph assets, small and synthetic generated benchmark
CSV assets, and lightweight paper-result artifacts. It intentionally excludes
private run logs, API response dumps, W&B state, local notebooks, and model
checkpoints.

## What Is Included

- `benchmark_builder/`: config schema, registry, orchestration, evaluation, and
  baseline adapters.
- `benchmark_specs/`: reusable benchmark suites.
- `paper_slices/`: frozen paper-facing experiment slices.
- `experiments/`: prompt generation, API/HF querying, SFT/GRPO data utilities,
  evaluation, and adapted LLM-CD baselines.
- `scripts/`: command-line entry points for benchmark runs, paper slices,
  classical baselines, result collection, and plotting.
- `causal_graphs/`: graph/data utilities and bundled bnlearn BIF graph files.
- `benchmark_data/`: generated small and synthetic CausalMix v1 prompt/answer
  CSVs plus manifests; large challenge CSVs are documented but not bundled.
- `benchmark_runs/` and `experiments/out/micad_paper/`: lightweight summaries
  and paper-ready tables/figures for auditability.
- `tests/`: smoke and regression tests for configs, anonymization, cleanup, and
  baseline adapters.

## Setup

Python 3.12 is the tested version.

```bash
conda create -n causalmix python=3.12 -y
conda activate causalmix
conda install -c conda-forge graphviz -y
pip install -r requirements.txt
```

or:

```bash
./setup.sh causalmix 3.12
```

For OpenAI-backed runs, export `OPENAI_API_KEY`. For Gemini-backed runs, export
`GOOGLE_API_KEY` or `GEMINI_API_KEY`. Local/HF runs require model access and the
optional HF dependencies in `requirements.txt`.

## Quick Start

Run the fast config checks:

```bash
python -m unittest \
  tests.test_benchmark_spec \
  tests.test_paper_slices \
  tests.test_prompt_anonymization
```

Inspect the canonical Sachs slice without querying models:

```bash
python scripts/run_paper_slice.py --config paper_slices/sachs_main.json --dry-run
```

Build prompts and metadata for a reusable benchmark config:

```bash
scripts/build-benchmark --config benchmark_specs/smoke_suite.json
```

Run a small benchmark end to end:

```bash
scripts/run-benchmark --config benchmark_specs/smoke_suite.json --dry-run
```

Remove `--dry-run` only after configuring the required API keys or local model
paths.

## Reproducing Paper Experiments

The main paper uses matched cells that vary one axis at a time: semantic cue
condition, data budget, data representation, or method class.

Primary paper entry points:

```bash
# Canonical Sachs attribution slice
python scripts/run_paper_slice.py --config paper_slices/sachs_main.json

# Full Sachs budget grid plus six-graph semantic-floor control
bash scripts/run_micad_paper_required.sh
```

Paper result aggregation and figure regeneration:

```bash
python scripts/collect_micad_paper_results.py
python scripts/plot_micad_paper_figures.py
python scripts/build_sachs_bootstrap_tables.py
```

See [docs/reproducibility.md](docs/reproducibility.md) for the full command map,
including model sweeps, classical baselines, post-training data generation, and
paper-ready artifact locations.

## Core Concepts

CausalMix evaluates four matched attribution families:

- `names_only`: semantic-only prompts with variable names but no samples.
- `real-name`: mixed-information prompts with original variable names and data.
- `anonymized`: the same data with placeholder variable names.
- data-only baselines: PC, GES, and ENCO run on matched samples.

Data-bearing prompts use two representations:

- `summary`: empirical histograms over observed assignments and intervention
  regimes.
- `matrix`: compact tabular/raw-row serialization.

Primary metrics include directed-edge F1, SHD, acyclicity, skeleton recovery,
ancestor recovery, parse validity, consensus metrics, and matched-cell contrast
metrics.

## Data Notes

Bundled graph sources:

- Cancer, Earthquake, Asia, Sachs, Child, Alarm BIF files.
- Diabetes and Pigs BIF files as large-graph stress-test sources.

Bundled generated benchmark CSVs:

- `benchmark_data/graphs/small/*.csv`
- `benchmark_data/graphs/synthetic/*.csv`
- `benchmark_data/summaries/*`

To refresh or restore the fixed CausalMix v1 benchmark assets from the
anonymous Hugging Face dataset release, install the Hub CLI and download the
dataset payload into `benchmark_data/`:

```bash
pip install -U huggingface_hub

hf download mixcausalbench/anonymous-data \
  --repo-type dataset \
  --local-dir benchmark_data \
  --include "graphs/small/**" \
  --include "graphs/synthetic/**" \
  --include "summaries/**"
```

The Hugging Face dataset root already contains `graphs/` and `summaries/`, so
the include patterns intentionally do not start with `benchmark_data/`. Large
challenge CSVs can be downloaded separately with `--include "graphs/large/**"`,
but they are multi-GB files.

The large generated CSVs are intentionally omitted from git-sized packaging.
They can be regenerated with:

```bash
python scripts/build_benchmark_data_suite.py
```


```bibtex
@inproceedings{lippe2022enco,
  author = {Lippe, Phillip and Cohen, Taco and Gavves, Efstratios},
  booktitle = {International Conference on Learning Representations},
  title = {Efficient Neural Causal Discovery without Acyclicity Constraints},
  url = {https://openreview.net/forum?id=eYciPrLuUhG},
  year = {2022}
}
```
