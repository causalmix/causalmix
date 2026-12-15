# CausalMix interactive benchmark

Open index.html locally or serve it as a static site. To regenerate it after
installing the package, run `python site/build.py ../causalmixv1 site/index.html`
from the code repository. The generator reads paper/model_scores.jsonl,
paper/results.jsonl and references/hc_bic_lite.json. It exports only aggregate
results. The example uses an original six-variable graph, separate from the
benchmark. All 128 edge selections are scored by the Python evaluator.
The results page is curated. Follow [the submission guide](../SUBMISSIONS.md)
to propose an additional result.

The default view compares the five original Lite graphs. Shared context and
Full budget use the intersections of complete (500, 32) records across seven
LLMs and two commercial LLMs, respectively. Scores come from the paper archive.
GIES uses the paper's final scores. The bundled baselines.json supplies
equal-graph means for HC-BIC, ENCO and TabCausal from the fixed-budget fits.
Ranks use the displayed precision and require complete coverage. Scorable
ENCO fits at the epoch limit count toward the mean. Diverged fits are excluded.
The adaptation view uses only verified modified Lite references. It covers
five pairs out of the 31 in the full adaptation submission track.
