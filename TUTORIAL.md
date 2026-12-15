# Run a paired evaluation

Install with `python -m pip install .` from the code checkout. Download
`causalmix-lite.zip` from the matching CausalMix-v1 dataset revision and
unpack it next to the code directory. The examples run locally without keys.

## 1. See why a high score can miss a change

```bash
DATA=../causalmix-lite
causalmix "$DATA" verify
python examples/explore.py "$DATA" asia.html
```

Open `asia.html` in a browser. Start with the original graph. It scores
87.5% directed F1 against the modified graph and misses its only new edge.
Remove the obsolete edge and select the replacement. Watch how the two
edit metrics distinguish these actions. This exercise reveals the answers.
Keep its contents out of model prompts.

## 2. Reproduce a reference submission

```bash
python examples/run_lite.py "$DATA" my_hc_bic.jsonl
python -m causalmix.evaluate "$DATA" my_hc_bic.jsonl --lite --labels original --regime combined --encoding raw
```

The example fits HC-BIC once to each of ten raw tables. Compare against
`references/hc_bic_lite.json` and the example submission
`references/hc_bic_lite.jsonl`. The release reference achieves 87.04% mean
directed F1 on original graphs and 89.65% on modified graphs. Lite covers
five small categorical systems and serves as a quick integration check.

## 3. Substitute your method

List the exact case IDs by omitting the submission file from the evaluator
command. In Python, iterate lazily to avoid loading many large tables at once.

```python
import json
from causalmix import CausalMix

suite = CausalMix.from_pretrained("../causalmix-lite")
cases = suite.cases(lite=True, labels="original", regime="combined", encoding="raw")
with open("predictions.jsonl", "x") as output:
    for case in cases:
        request = case.prompt()
        for rep in range(1, 4):
            # Implement predict(messages, schema) with your model client.
            prediction = predict(request["messages"], request["schema"])
            row = dict(case_id=case.id, replicate=rep, prediction=prediction)
            print(json.dumps(row, allow_nan=False), file=output)
```

Submit one JSON object per line with exactly the three fields shown above.
IDs follow `graph/world/labels/arm/regime/encoding`. Replicates start at 1.
Submit the unmodified output object or JSON null for an unparseable
response. For a statistical estimator, use `causalmix.report` to convert
a list of directed edges. Keep evaluator fields and the other world's
prediction out of each request. Use independent conversations.

```bash
python -m causalmix.evaluate "$DATA" predictions.jsonl --lite --labels original --regime combined --encoding raw --replicates 3
```

Missing, duplicate and unselected attempts invalidate the submission.
For the [primary track](SUBMISSIONS.md), keep 31 graphs and use
`--track full` instead of the Lite filters. Record a context overflow with
`"status": "CTX", "prediction": null` for each scheduled replicate.
Each overflow contributes zero to the 31-graph mean. Smaller shared sets
are useful for additional comparisons.
For a custom set, pass the filtered cases to `causalmix.evaluate.evaluate`
and publish the selected IDs, excluded graphs and reasons with the results.
An unattempted case is missing. A captured invalid response scores as an
empty prediction. Report dataset revision, method, inference settings,
number of attempts and coverage. Keep the same input budget for paired comparisons.

## 4. Interpret the scores

The evaluator averages attempts within graph and weights graphs equally
within each condition. Fractions range from 0 to 1. Lower SHD is better.
Validity includes every attempt. Acyclicity is conditional on valid outputs.
For raw combined inputs, both predictions are assessed against the same edit sets.

| Metric | Definition |
|---|---|
| introduced_recall | Fraction of newly added directed edges predicted |
| obsolete_retention | Fraction of removed directed edges still predicted |
| unchanged_recall | Fraction of edges common to both targets predicted |
| spurious_count | Number of predicted edges outside both targets |

A null ratio has no eligible denominator. Low obsolete retention can also
result from empty outputs. Read it alongside introduced recall and validity.
`modified_minus_original` pairs graph, labels and replicate. F1 and SHD use
each input's own target. Edit metrics use the same original and modified
targets for both inputs. A positive introduced-recall difference indicates
more new edges predicted after the change.

## 5. Scale up

Set DATA to the full snapshot and drop `--lite` for the 31 pairs.
Use `suite.cases(regime="observational-only")` or
`suite.cases(regime="interventional-only")` for matched sample subsets.
Use `suite.cases(arm="names")` or `suite.cases(arm="metadata")` for controls.
Anonymous labels preserve column order, types and state counts. Seven
Gaussian or mixed systems retain observational summaries even when no
observational samples are shown. The observational-only target remains the
generating DAG. Report skeleton F1 since observations can leave directions
ambiguous. Fresh simulator draws with different seeds change samples while
keeping the packaged mechanisms fixed.
