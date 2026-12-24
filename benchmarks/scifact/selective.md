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
