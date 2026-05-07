# CausalMix Benchmark Data

This directory contains generated prompt/answer benchmark CSVs and manifests.

Bundled configs:

- `graphs/small/`: Cancer, Earthquake, Asia, Sachs, Child, and Alarm.
- `graphs/synthetic/`: six Synthetic-25 topology controls.
- `summaries/`: dataset summary tables generated from the benchmark assets.

The large challenge CSVs are intentionally not bundled in this git-sized
artifact. Their BIF graph sources are included under
`causal_graphs/real_data/large_graphs/`, and the large CSVs can be regenerated
with:

```bash
python scripts/build_benchmark_data_suite.py
```

CSV schema:

- `dataset`
- `config_index`
- `prompt_style`
- `benchmark_view`
- `anonymize`
- `obs_per_prompt`
- `int_per_combo`
- `row_order`
- `col_order`
- `shuffles_per_graph`
- `wrapper_mode`
- `append_format_hint`
- `reasoning_guidance`
- `hist_mass_keep_frac`
- `data_idx`
- `shuffle_idx`
- `prompt_text`
- `answer`

All rows are generated benchmark prompts and gold adjacency answers; they do
not contain human-subject data.
