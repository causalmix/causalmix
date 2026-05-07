# Sachs Figure 1 Result Collection

Collected from saved response/prediction CSVs and `scripts/responses/sachs/sachs_summary.csv` for `gpt-5.2-pro`; raw predictions are evaluated against `causal_graphs/real_data/small_graphs/sachs.bif` when needed.

## Audit

Missing or under-replicated cells:
- llm_anonymized gpt-5.2-pro summary anonymized N=2000 M=0: valid=2/3 rows=2 exists=1 source=scripts/responses/sachs/responses_obs2000_int0_shuf1_p5_anon_reasonconcise_summary_gpt-5.2-pro.csv
- llm_anonymized gpt-5.2-pro summary anonymized N=3000 M=0: valid=1/3 rows=1 exists=1 source=scripts/responses/sachs/responses_obs3000_int0_shuf1_p1_anon_reasonconcise_summary_gpt-5.2-pro.csv
- llm_anonymized gpt-5.2-pro summary anonymized N=4000 M=0: valid=1/3 rows=1 exists=1 source=scripts/responses/sachs/responses_obs4000_int0_shuf1_p1_anon_reasonconcise_summary_gpt-5.2-pro.csv

## Summary F1

- enco_ceiling anonymized M=50: F1=0.952 (n=5, sd=0.048)
- enco_ceiling anonymized M=100: F1=0.971 (n=1, sd=0.000)
- enco_ceiling anonymized M=200: F1=1.000 (n=5, sd=0.000)
- enco_ceiling anonymized M=500: F1=1.000 (n=1, sd=0.000)
- enco_observational anonymized M=0: F1=0.000 (n=5, sd=0.000)
- enco_observational anonymized M=0: F1=0.000 (n=5, sd=0.000)
- ges_anchor anonymized M=0: F1=0.445 (n=5, sd=0.073)
- ges_anchor anonymized M=0: F1=0.595 (n=5, sd=0.135)
- ges_anchor anonymized M=0: F1=0.788 (n=5, sd=0.000)
- ges_anchor anonymized M=0: F1=0.828 (n=5, sd=0.034)
- ges_anchor anonymized M=0: F1=0.882 (n=5, sd=0.000)
- llm_anonymized anonymized M=0: F1=0.461 (n=3, sd=0.034)
- llm_anonymized anonymized M=0: F1=0.444 (n=2, sd=0.000)
- llm_anonymized anonymized M=0: F1=0.345 (n=1, sd=0.000)
- llm_anonymized anonymized M=0: F1=0.483 (n=1, sd=0.000)
- llm_anonymized anonymized M=0: F1=0.463 (n=3, sd=0.032)
- llm_anonymized anonymized M=50: F1=0.463 (n=3, sd=0.032)
- llm_anonymized anonymized M=100: F1=0.444 (n=3, sd=0.000)
- llm_anonymized anonymized M=200: F1=0.444 (n=3, sd=0.000)
- llm_real real M=0: F1=0.538 (n=3, sd=0.037)
- llm_real real M=0: F1=0.575 (n=3, sd=0.010)
- llm_real real M=0: F1=0.596 (n=3, sd=0.101)
- llm_real real M=0: F1=0.556 (n=3, sd=0.102)
- llm_real real M=0: F1=0.610 (n=3, sd=0.068)
- llm_real real M=50: F1=0.624 (n=3, sd=0.037)
- llm_real real M=100: F1=0.532 (n=3, sd=0.043)
- llm_real real M=200: F1=0.545 (n=3, sd=0.059)
- pc_anchor anonymized M=0: F1=0.423 (n=5, sd=0.055)
- pc_anchor anonymized M=0: F1=0.500 (n=5, sd=0.077)
- pc_anchor anonymized M=0: F1=0.484 (n=5, sd=0.084)
- pc_anchor anonymized M=0: F1=0.600 (n=5, sd=0.163)
- pc_anchor anonymized M=0: F1=0.600 (n=5, sd=0.077)
- semantic_floor names_only M=0: F1=0.471 (n=3, sd=0.050)
