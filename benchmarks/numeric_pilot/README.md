# Second source-grounded pilot

This corpus uses short, AI-assisted paraphrases of three public NASA and USGS reference pages about Webb, Mars, and earthquake magnitude. The source URLs are in `make.py`. The 28 claims (14 supported and 14 deliberately unsupported) are constructed examples, not quotes from those agencies. They are not independently human-labeled and do not represent a natural article benchmark.

## Reproduce

From the repository root (with SourceTracker installed):

```sh
python benchmarks/numeric_pilot/make.py
sourcetracker build benchmarks/numeric_pilot/corpus --embedder hashing --db /tmp/st-numeric.db
sourcetracker evaluate benchmarks/numeric_pilot/labels.json --db /tmp/st-numeric.db --json
```

The baseline uses the previous implementation. The new implementation checks a closely related candidate sentence for mismatching same-unit numbers or incompatible years in otherwise identical dates. It does not change passage ranking. See the JSON files for raw counts and individual failures.

| Metric | Baseline | With numeric check |
|---|---:|---:|
| Correct citation links | 28/28 | 28/28 |
| Passage top-1 | 13/14 | 13/14 |
| Unsupported claims flagged | 3/14 | 9/14 |
| Supported claims incorrectly flagged | 3/14 | 3/14 |
| Unsupported flag precision | 0.50 | 0.75 |
| Unsupported flag recall | 0.214 | 0.643 |
| Unsupported flag F1 | 0.30 | 0.692 |

On the earlier 15-case pilot, unsupported-flag F1 increased from 0.40 to 0.769 (2/6 to 5/6 unsupported claims flagged; two false alarms in both runs).

Neither test measures MiniLM accuracy. Both use the offline hashing embedder. The numeric check cannot reliably handle negation, entity replacement, different units or complex quantities, and may incorrectly flag distinct quantities sharing a unit and similar context. Similarity and number agreement do not establish entailment. Uncited repetition was not evaluated in this pilot. A larger independently annotated corpus and an NLI comparison are next steps.
