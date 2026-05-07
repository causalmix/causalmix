# Contributing

Thank you for helping improve CausalMix.

## Development Checks

Run the lightweight checks before sending changes:

```bash
python -m unittest \
  tests.test_benchmark_spec \
  tests.test_paper_slices \
  tests.test_prompt_anonymization
```

For changes to benchmark configs or adapters, also run:

```bash
python -m unittest tests.test_external_llm_baselines tests.test_takayama_scd
```

## Adding a Benchmark

Prefer config-driven additions under `benchmark_specs/`. Use
`benchmark_specs/authoring_demo.json` and
`docs/tutorials/benchmark_authoring.md` as the starting point.

Keep new generated outputs out of git unless they are small, public, and useful
for reproducibility. Large outputs should be regenerable from a config and
documented in `docs/artifact_manifest.md`.

## Double-Blind Hygiene

For anonymous-review branches, do not commit:

- personal paths or usernames,
- API keys or endpoint secrets,
- W&B/log directories,
- local model checkpoints,
- raw private response dumps.

Run the scan in `docs/anonymization.md` before packaging.

