"""Tests 6 & 9: SFT formatting for Tasks A/B/C and sealed evaluation leakage exclusion."""

from __future__ import annotations

import json
from pathlib import Path

from src.formatters.sft_builder import SftDatasetBuilder


def test_sft_builder_tasks_and_leakage_exclusion(temp_training_env):
    builder = SftDatasetBuilder(temp_training_env)
    man = builder.build_task_dataset(task="circuit_generation", include_general_mix=True)
    assert man["counts"]["train"] >= 1
    assert man["sealed_eval_leakage_checked"] is True

    train_lines = Path(man["files"]["train"]).read_text(encoding="utf-8").splitlines()
    train_pids = {json.loads(ln)["project_id"] for ln in train_lines if ln.strip()}
    assert "eval_bench_001" not in train_pids

    man_b = builder.build_task_dataset(task="requirements_understanding")
    assert man_b["task"] == "requirements_understanding"
    man_c = builder.build_task_dataset(task="circuit_interpretation")
    assert man_c["task"] == "circuit_interpretation"
