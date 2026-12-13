"""Phase 15 Original Model Baseline Evaluation Runner."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.config import TrainingEngineConfig
from src.dataset_loader.loader import DataEngineLoader
from src.evaluation.metrics import aggregate_metrics, evaluate_circuit_output


class BaselineEvaluator:
    """Runs the unmodified base model on the sealed golden benchmark and saves baseline metrics."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.loader = DataEngineLoader(config.get_data_engine_root())

    def load_benchmark_tasks(self, benchmark_path: Path | None = None) -> list[dict[str, Any]]:
        if benchmark_path and benchmark_path.exists():
            rows = [json.loads(ln) for ln in benchmark_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            rows = self.loader.load_jsonl("evaluation_collection")
        return rows

    def run_baseline(
        self,
        generate_fn: Callable[[str], str],
        model_id: str,
        model_revision: str = "unmodified",
        tokenizer_revision: str = "unmodified",
        benchmark_version: str = "1.0.0",
        inference_params: dict[str, Any] | None = None,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        eval_cfg = self.config.load_yaml("evaluation.yaml")
        bpath = Path(eval_cfg.get("benchmark_path", ""))
        if not bpath.is_absolute():
            bpath = (self.config.root_dir / bpath).resolve()
        tasks = self.load_benchmark_tasks(bpath if bpath.exists() else None)
        annotations = {a["project_id"]: a for a in self.loader.load_jsonl("natural_language_annotations")}

        records: list[dict[str, Any]] = []
        eval_results: list[dict[str, Any]] = []
        for task in tasks:
            pid = task.get("project_id", "unknown")
            ir = task.get("circuit_ir") or {}
            ann = annotations.get(pid, {})
            spec = ir.get("spec") or {}
            comps_desc = [
                {
                    "ref": c.get("ref"),
                    "mpn": c.get("mpn"),
                    "value": c.get("value"),
                    "package": c.get("package"),
                    "footprint": c.get("footprint_id"),
                }
                for c in ir.get("components", [])
            ]
            prompt = (
                f"Requirements: {ann.get('prompt_text') or task.get('project_name', pid)}\n"
                f"CircuitSpec: {json.dumps(spec)}\n"
                f"Verified Components: {json.dumps(comps_desc)}"
            )
            output = generate_fn(prompt)
            metrics = evaluate_circuit_output(output, ir)
            eval_results.append(metrics)
            records.append({
                "project_id": pid,
                "prompt": prompt,
                "generated_output": output,
                "validation": metrics,
            })

        baseline = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_id": model_id,
            "model_revision": model_revision,
            "tokenizer_revision": tokenizer_revision,
            "benchmark_version": benchmark_version,
            "inference_params": inference_params or {"temperature": 0.0, "do_sample": False},
            "aggregate_metrics": aggregate_metrics(eval_results),
            "tasks": records,
        }
        dest = output_path or (self.config.experiments_dir / "baseline" / "base_model_baseline.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
        return baseline
