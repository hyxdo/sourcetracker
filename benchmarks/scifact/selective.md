# Selective citation verification

This experiment asks whether the existing MiniLM/DeBERTa pipeline can issue fewer wrong decisions if it is allowed to defer uncertain cases to human review.

All claims in the previously observed SciFact development split, and any training claims sharing their cited documents, are excluded. The remaining published training claims are grouped by connected claim/document components. Groups, not individual pairs, are assigned to separate fit, calibration, and test partitions with deterministic seed 27. Assertions prevent either claim IDs or document IDs from crossing partitions.

The verifier fits a logistic regression to centered NLI logits and the highest MiniLM similarity score on the fit split. The calibration partition chooses separate thresholds for supporting and unsupported verdicts, aiming for at least 85% empirical precision with at least 10 calibration decisions for each verdict. If no threshold qualifies, that verdict is disabled. Values between the two thresholds are sent to review. This is not a guarantee of 85% precision on new data.

The test split is untouched until evaluation. We report coverage, conditional accuracy, per-verdict precision and recall, false unsupported and false supported decisions, and the uncalibrated baselines. Abstentions count against recall rather than disappearing from the denominator. We do not claim full-corpus retrieval or fact-checking accuracy.

Run after installing the CPU inference dependencies described in the workflow and obtaining the original SciFact archive:

```sh
python benchmarks/scifact/calibrate.py --corpus data/corpus.jsonl --train data/claims_train.jsonl --excluded-dev data/claims_dev.jsonl --output results/selective.json
```

The fitted verifier is an experiment, not a production default. The report includes input hashes and the workflow artifact includes split membership and test predictions.

## Results (2026-12-24)

[Successful evaluation run](https://github.com/hyxdo/sourcetracker/actions/runs/51559671155) and [per-pair artifact](https://github.com/hyxdo/sourcetracker/actions/runs/51559671155/artifacts/17757800632). The 272 excluded claims left 609 cited pairs partitioned into 365 fit, 122 calibration and 122 held-out test pairs. Test documents (80) do not overlap the other partitions.

| Method | Decisions | Correct decisions | Accuracy among decisions | Incorrect unsupported flags |
|---|---:|---:|---:|---:|
| MiniLM similarity + numeric check | 122 | 66 | 54.1% | 2 |
| Uncalibrated MiniLM + NLI | 122 | 90 | 73.8% | 29 |
| Logistic calibration, no abstention | 122 | 99 | 81.1% | 15 |
| Selective verifier | 42 | 36 | 85.7% | 4 |

The full-coverage logistic classifier improves accuracy by 7.4 percentage points over the NLI baseline, while trading some unsupported recall for fewer false flags. The selective verifier issues 12 supported verdicts (10 correct, 83.3% precision) and 30 unsupported verdicts (26 correct, 86.7% precision). It defers 80/122 pairs, so its 85.7% selective accuracy must not be compared as full-coverage accuracy. The 85% calibration precision target was not met for the supported class on held-out data. Unsupported recall with abstentions included is 33.3%. The experiment is promising for human review, not yet suitable for replacing the existing default.

See [selective-results.json](selective-results.json) for exact counts, thresholds and hashes. The first successful evaluation used commit 122d4f5; a subsequent import-only fix keeps the core test dependencies lightweight without changing the algorithm.
