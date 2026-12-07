import csv
import json

import numpy as np

from bocpd_watermark.benchmark import run_benchmark


def test_small_workflow_and_saved_data(tmp_path):
    spec = {"replicates": 3, "seed": 5, "lengths": [16], "layouts": ["single", "null"],
            "prevalences": [0.5], "deltas": [2], "levels": [0.05],
            "calibration": {"null_replicates": 2, "signal_replicates": 4}}
    summary = run_benchmark(spec, tmp_path, progress=lambda *args, **kwargs: None)
    assert len(summary) == 8
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["rows"] == 24
    with (tmp_path / "replicates.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for entry in summary:
        original = [r for r in rows if r["case"] == entry["case"] and r["method"] == entry["method"]]
        assert np.isclose(entry["region_fdr"], np.mean([float(r["region_fdp"]) for r in original]))
    assert len(list(tmp_path.glob("example_*.npz"))) == 2
    assert (tmp_path / "summary.txt").exists()

    assert set(r['method'] for r in rows) == {'bayes_offline', 'bayes_online', 'wiser', 'aol'}
    with (tmp_path / 'calibration_sequences.csv').open() as f:
        calibration = list(csv.DictReader(f))
    assert {r['seed'] for r in rows}.isdisjoint({r['seed'] for r in calibration})
    assert (tmp_path / 'calibration_selected.csv').exists()
    with (tmp_path / 'calibration_selected.csv').open() as f:
        choices = list(csv.DictReader(f))
    for r in choices:
        assert float(r['signal_fdr']) <= float(r['level'])
        assert float(r['null_fdr']) <= float(r['level'])
