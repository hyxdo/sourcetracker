from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np

folder = Path(__file__).resolve().parents[1] / "benchmarks" / "scifact"
sys.path.insert(0, str(folder))
try:
    spec = spec_from_file_location("selective_benchmark", folder / "calibrate.py")
    cal = module_from_spec(spec)
    spec.loader.exec_module(cal)
finally:
    sys.path.remove(str(folder))


def test_groups_do_not_cross_splits():
    rows = [{"claim_id": i, "doc_id": i // 2} for i in range(40)]
    # Multiple citations of one claim also force their documents into one group.
    rows.append({"claim_id": 0, "doc_id": 3})
    parts = cal.partition(rows)
    assert sum(map(len, parts)) == len(rows)
    assert all(parts)
    assert parts == cal.partition(rows)
    for i in range(3):
        for j in range(i):
            for key in ("claim_id", "doc_id"):
                assert not ({r[key] for r in parts[i]} & {r[key] for r in parts[j]})


def test_thresholds_and_abstention():
    p = np.array([0.51, 0.6, 0.7, 0.8, 0.9])
    correct = np.array([False, False, True, True, True])
    assert cal.choose_threshold(p, correct, target=0.9, minimum=2) == 0.7
    assert cal.choose_threshold(p, correct, target=0.9, minimum=4) is None
    pred = cal.decisions(np.array([0.1, 0.5, 0.9]), 0.8, 0.8)
    assert pred.tolist() == [0, -1, 1]
    assert cal.decisions(p, None, None).tolist() == [-1] * 5
    report = cal.selective_report(np.array([0, 1, 1]), pred)
    assert report["coverage"] == 2 / 3
    assert report["support"]["recall"] == 0.5
