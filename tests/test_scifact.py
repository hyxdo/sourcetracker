from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from sourcetracker.embed import HashingEmbedder

spec = spec_from_file_location(
    "scifact_benchmark",
    Path(__file__).resolve().parents[1] / "benchmarks" / "scifact" / "run.py",
)
bench = module_from_spec(spec)
spec.loader.exec_module(bench)


def test_known_document_evaluation():
    documents = {
        1: {"abstract": ["The experiment used 100 meters of cable."]},
        2: {"abstract": ["The project measured rainfall in Ohio."]},
    }
    claims = [
        {"id": 1, "claim": "The experiment used 100 meters of cable.",
         "cited_doc_ids": [1, 2, 2],
         "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "claim": "The experiment used 200 meters of cable.",
         "cited_doc_ids": [1],
         "evidence": {"1": [{"label": "CONTRADICT", "sentences": [0]}]}},
    ]
    samples = bench.examples_from_records(claims, documents)
    assert len(samples) == 3
    rows = bench.rank_candidates(samples, documents, HashingEmbedder())
    report = bench.summarize(rows)
    assert report["retrieval"]["top1"] == 1.0
    assert report["labels"] == {"SUPPORT": 1, "NO_EVIDENCE": 1, "CONTRADICT": 1}
    assert report["unsupported_flags"]["similarity_support"]["fn"] == 1
    assert report["unsupported_flags"]["guard_support"]["fn"] == 0
    assert report["unsupported_flags"]["guard_support"]["fp"] == 0
