# Double-Blind Release Notes

This repository is prepared for anonymous review.

## What Was Removed

- Git history from the source workspace.
- Local notebooks with absolute paths.
- Private API response dumps and prompt logs.
- W&B run directories and generated training logs.
- Model checkpoints and merged adapters.
- Local debug launchers containing cluster-specific account paths.
- The large generated benchmark-data cache.

## What Remains

- Source code required to generate prompts, query models, run baselines, score
  outputs, and build paper figures.
- Public bnlearn BIF graph assets.
- Generated small and synthetic benchmark CSV assets.
- Paper-slice configs and lightweight result summaries.
- Public provenance for third-party graph/data-generation utilities.

## Reviewer-Safe Defaults

- Plotting scripts write to `paper_figures/`, not to an external paper repo.
- Local checkpoint references are placeholders.
- Generated outputs use relative repository paths where possible.
- The large benchmark CSV tier is documented as regenerable rather than bundled.

## Pre-Submission Check

Run:

```bash
rg -n "(/h[o]me/|/Us[e]rs/|/scr[a]tch/|/w[o]rk/|@.*[.]edu|affiliation|institution|hosted-dataset-name)" . \
  --glob '!docs/anonymization.md'
```

Review any matches manually. Expected benign matches include third-party
license/citation metadata and generic paper-template words.
