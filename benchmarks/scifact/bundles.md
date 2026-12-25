# Evidence bundle retrieval

The review command can optionally select a bounded set of source sentences using one of three strategies: plain semantic ranking, BM25/cosine reciprocal rank fusion, or a contiguous window scored by the same fusion. All return sentence IDs and text in the original document order. This is candidate evidence only; it does not change citation statuses or prove that a claim is supported.

```sh
sourcetracker review --status all --bundle-size 3 --bundle-method hybrid
sourcetracker review --article policy-brief --bundle-size 3 --bundle-method contiguous --json
```

This experiment compares equal three-sentence budgets on the previously explored SciFact development split. It preserves separately annotated alternative rationales: a complete hit means every sentence of at least one rationale is retrieved, not merely any sentence in their union. It also reports pairs for which all annotated rationales require multiple sentences. The lexical term scores use BM25 calculated within the cited abstract; semantic and lexical rankings are fused equally with a fixed rank constant of 10. Contiguous selection chooses the highest sum of fused scores over windows of the same size.

No gold evidence is used to select the bundles. The source document is given, so this does not measure open-corpus search or verification. The development set has already been examined and results should be considered exploratory, not a new held-out test.

```sh
python benchmarks/scifact/bundles.py --corpus data/corpus.jsonl --claims data/claims_dev.jsonl --embedder hashing --output results/bundles-hashing.json
python benchmarks/scifact/bundles.py --corpus data/corpus.jsonl --claims data/claims_dev.jsonl --embedder minilm --output results/bundles-minilm.json
```
