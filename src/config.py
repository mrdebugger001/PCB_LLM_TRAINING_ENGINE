"""Configuration loading for PCB_LLM_TRAINING_ENGINE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


class TrainingEngineConfig(BaseModel):
    root_dir: Path = Field(default_factory=get_project_root)

    @property
    def configs_dir(self) -> Path:
        return self.root_dir / "configs"

    @property
    def training_data_dir(self) -> Path:
        return self.root_dir / "training_data"

    @property
    def experiments_dir(self) -> Path:
        return self.root_dir / "experiments"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root_dir / "checkpoints"

    @property
    def adapters_dir(self) -> Path:
        return self.root_dir / "adapters"

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / "reports"

    @property
    def logs_dir(self) -> Path:
        return self.root_dir / "logs"

    def load_yaml(self, filename: str) -> dict[str, Any]:
        target = self.configs_dir / filename
        with target.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def get_data_engine_root(self) -> Path:
        ds_cfg = self.load_yaml("dataset.yaml")
        rel = ds_cfg.get("data_engine_root", "../PCB_DATA_ENGINE")
        p = Path(rel)
        return p if p.is_absolute() else (self.root_dir / p).resolve()

    def ensure_directories(self) -> None:
        for d in [
            self.training_data_dir / "audit",
            self.training_data_dir / "prepared",
            self.training_data_dir / "tokenized",
            self.experiments_dir / "baseline",
            self.experiments_dir / "smoke_test",
            self.experiments_dir / "sft_runs",
            self.checkpoints_dir,
            self.adapters_dir,
            self.reports_dir,
            self.logs_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)
