from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

DEFAULT_SEEDS = [13, 42, 7, 21, 99]


def experiment_dir(root: str | Path, experiment_id: str, variant: str | None = None) -> Path:
    path = Path(root) / "experiments" / experiment_id
    if variant:
        path = path / variant
    return path


def seed_dir(
    root: str | Path, experiment_id: str, seed: int, variant: str | None = None
) -> Path:
    return experiment_dir(root, experiment_id, variant) / "seeds" / f"seed_{seed}"


def write_manifest(
    root: str | Path,
    experiment_id: str,
    name: str,
    seeds: list[int],
    variant: str | None = None,
    dataset_version: str | None = None,
    model_config: dict | None = None,
):
    base = experiment_dir(root, experiment_id, variant)
    base.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": experiment_id,
        "name": name,
        "variant": variant,
        "seeds": [int(seed) for seed in seeds],
        "dataset_version": dataset_version,
        "model": model_config or {},
    }
    with open(base / "experiment.yaml", "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=True)
    return base


def aggregate_seeds(
    root: str | Path, experiment_id: str, variant: str | None = None
) -> pd.DataFrame | None:
    base = experiment_dir(root, experiment_id, variant)
    paths = sorted(base.glob("seeds/seed_*/metrics.json"))
    rows = []
    for path in paths:
        seed = int(path.parent.name.split("_")[-1])
        rows.append({"seed": seed, **json.loads(path.read_text())})
    if not rows:
        return None
    frame = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)
    frame.to_csv(base / "seed_metrics.csv", index=False)
    numeric = frame.drop(columns=["seed"]).select_dtypes(include=["number"])
    summary = pd.DataFrame(
        {
            "mean": numeric.mean(),
            "std": numeric.std(ddof=1),
            "n": numeric.count(),
        }
    )
    summary.to_csv(base / "summary.csv")
    with open(base / "summary.json", "w") as handle:
        json.dump(
            {
                "experiment_id": experiment_id,
                "variant": variant,
                "seeds": frame["seed"].tolist(),
                "metrics": summary.reset_index().rename(columns={"index": "metric"}).to_dict(
                    orient="records"
                ),
            },
            handle,
            indent=2,
        )
    return summary
