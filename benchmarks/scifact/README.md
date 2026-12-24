# SciFact known-document evaluation

SourceTracker's constructed pilots test the pipeline under controlled conditions. This experiment instead uses the published SciFact development split by Wadden et al. (2020), which contains expert-written claims and annotated evidence from scientific abstracts.

- Dataset and documentation: https://github.com/allenai/scifact
- Paper: https://arxiv.org/abs/2004.14974
- Claims and annotations: CC BY 4.0; abstract corpus: ODC-By 1.0 (see the original repository's LICENSE.md).

No dataset text is committed. Download the original archive from the dataset repository, extract it, and point the script at corpus.jsonl and claims_dev.jsonl.

## Method

Each unique claim and explicitly cited abstract becomes one example. A cited abstract without an annotated rationale is treated as NO_EVIDENCE, not as a contradiction. Each abstract sentence is a passage. Cosine similarity ranks the sentences, and the standard SourceTracker thresholds and numerical consistency check classify support. The oracle document is given; this is **not** full-corpus retrieval, citation extraction, or article-level auditing.

The experimental natural language inference (NLI) variant retrieves the top three MiniLM sentences, restores their original order, concatenates them, and predicts SUPPORT, CONTRADICT, or NO_EVIDENCE using the cross-encoder/nli-deberta-v3-small model. No thresholds are tuned on this split. This model is not part of the production pipeline.

The reported retrieval metric counts the first retrieved annotated rationale sentence, not whether all evidence for a claim was retrieved. Unsupported-flag scores combine CONTRADICT and NO_EVIDENCE as positives. The report also breaks recall down by those two labels. Comparisons with published SciFact full-pipeline metrics would be misleading because this experiment gives the model the cited document.

## Reproduce

Install SourceTracker, obtain the dataset using the upstream instructions, then run:

```sh
python benchmarks/scifact/run.py --corpus data/corpus.jsonl --claims data/claims_dev.jsonl --embedder hashing --output results/hashing.json
pip install -e '.[embeddings]'
pip install sentencepiece protobuf
python benchmarks/scifact/run.py --corpus data/corpus.jsonl --claims data/claims_dev.jsonl --embedder minilm --nli --output results/minilm.json
```

The GitHub Actions workflow uses pinned CPU inference dependencies. Input SHA-256 hashes and per-example prediction metadata are saved alongside the summary for reproducibility. Model weights are downloaded from their published repositories on first use. The benchmark is exploratory: no claim of factual verification reliability follows from this evaluation alone.

## Results (2026-12-24)

[Completed GitHub Actions run](https://github.com/hyxdo/sourcetracker/actions/runs/51552680072) tested 339 distinct cited pairs across 300 claims: 138 SUPPORT, 71 CONTRADICT, and 130 NO_EVIDENCE. [Raw summaries](.) include input hashes; the [workflow artifact](https://github.com/hyxdo/sourcetracker/actions/runs/51552680072/artifacts/17755165218) contains per-pair results.

| Method | Unsupported precision | Unsupported recall | Unsupported F1 | Accuracy | False positives |
|---|---:|---:|---:|---:|---:|
| Hashing + numeric check | 67.2% | 80.6% | 73.3% | 65.2% | 79/138 |
| MiniLM + numeric check | 92.6% | 24.9% | 39.2% | 54.3% | 4/138 |
| MiniLM + experimental NLI | 66.0% | 96.5% | 78.4% | 68.4% | 100/138 |

The numeric check did not change predictions on these pairs. MiniLM retrieved an annotated evidence sentence first in 55.5% of 209 evidence-bearing pairs, versus 46.9% for hashing. Top-three evidence recall was 82.3% versus 78.9%. NLI made fewer unsupported-label misses (7 vs. 151 for MiniLM alone), but it incorrectly flagged 100 supported pairs. It must not be enabled by default on the strength of this result. The next experiment should calibrate an abstaining verifier on a separate training partition and test it on an untouched split; this dev evaluation has already been observed.
