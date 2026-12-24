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
