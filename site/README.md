# CausalMix interactive benchmark

Open index.html locally or serve it as a static site. To regenerate it after
installing the package, run `python site/build.py ../causalmixv1 site/index.html`
from the code repository. The generator reads paper/model_scores.jsonl,
paper/results.jsonl and references/hc_bic_lite.json. It exports only aggregate
results. The example uses an original six-variable graph, separate from the
benchmark. All 128 edge selections are scored by the Python evaluator.
The results page is curated. Follow [the submission guide](../SUBMISSIONS.md)
to propose an additional result.
