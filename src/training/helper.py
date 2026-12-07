from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import yaml

from src.training.logger import RunLogger

__all__ = ["RunLogger", "save_run"]


def save_run(
    out_dir: str | Path,
    frame: pd.DataFrame,
    metrics: dict,
    config: dict,
    checkpoint=None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "predictions.csv", index=False)
    pd.Series(metrics).to_json(out_dir / "metrics.json", indent=2)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config))
    if checkpoint is not None:
        torch.save(checkpoint, out_dir / "checkpoint.pt")
    return out_dir
