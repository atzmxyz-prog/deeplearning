from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.experiments import aggregate_seeds, seed_dir, write_manifest


def test_seed_layout_and_summary():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_manifest(root, "E99_test", "Test", [13, 42], model_config={"x": 1})
        assert (root / "experiments" / "E99_test" / "experiment.yaml").exists()
        for seed, value in [(13, 1.0), (42, 3.0)]:
            path = seed_dir(root, "E99_test", seed)
            path.mkdir(parents=True)
            (path / "metrics.json").write_text(json.dumps({"RMSE": value, "MCC": value / 10}))
        summary = aggregate_seeds(root, "E99_test")
        assert summary is not None
        assert abs(summary.loc["RMSE", "mean"] - 2.0) < 1e-9
        assert abs(summary.loc["RMSE", "std"] - 2.0**0.5) < 1e-9
        assert summary.loc["RMSE", "n"] == 2


if __name__ == "__main__":
    test_seed_layout_and_summary()
    print("test_seed_layout_and_summary: ok")
