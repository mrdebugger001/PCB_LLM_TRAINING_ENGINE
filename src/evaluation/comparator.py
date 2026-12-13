"""Phase 19 Comparative Base vs Fine-Tuned Engineering Evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

from src.baseline_evaluation.runner import BaselineEvaluator
from src.config import TrainingEngineConfig


class AdapterEvaluator:
    """Compares unmodified base model against trained adapter on identical golden benchmarks."""

    METRICS = [
        ("json_validity_rate", "JSON validity"),
        ("component_selection_accuracy", "Component selection"),
        ("skidl_compile_rate", "SKiDL compile rate"),
        ("connectivity_equivalence_rate", "Connectivity equivalence"),
        ("erc_pass_rate", "ERC success"),
        ("drc_pass_rate", "DRC success"),
        ("requirements_coverage", "Requirements coverage"),
    ]

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.baseline_runner = BaselineEvaluator(config)

    def compare(
        self,
        base_generate_fn: Callable[[str], str],
        trained_generate_fn: Callable[[str], str],
        model_id: str,
        adapter_path: str,
        contaminated: bool = False,
        reproducible: bool = True,
    ) -> dict[str, Any]:
        base_res = self.baseline_runner.run_baseline(
            generate_fn=base_generate_fn,
            model_id=model_id,
            output_path=self.config.experiments_dir / "baseline" / "base_model_baseline.json",
        )
        ft_res = self.baseline_runner.run_baseline(
            generate_fn=trained_generate_fn,
            model_id=f"{model_id}+adapter",
            model_revision=adapter_path,
            output_path=self.config.reports_dir / "finetuned_eval_raw.json",
        )

        bm = base_res["aggregate_metrics"]
        fm = ft_res["aggregate_metrics"]
        comparison_rows: list[dict[str, Any]] = []
        for key, label in self.METRICS:
            bv = bm.get(key)
            fv = fm.get(key)
            diff = round(fv - bv, 4) if (bv is not None and fv is not None) else None
            comparison_rows.append({"metric": label, "key": key, "base_model": bv, "trained_model": fv, "difference": diff})

        eval_cfg = self.config.load_yaml("evaluation.yaml")
        target_imp = float(eval_cfg.get("adoption_min_improvement_pct", 5.0)) / 100.0
        conn_diff = (fm.get("connectivity_equivalence_rate") or 0.0) - (bm.get("connectivity_equivalence_rate") or 0.0)
        comp_diff = (fm.get("component_selection_accuracy") or 0.0) - (bm.get("component_selection_accuracy") or 0.0)
        erc_diff = (fm.get("erc_pass_rate") or 0.0) - (bm.get("erc_pass_rate") or 0.0)

        regressed = (conn_diff < 0) or (comp_diff < 0) or (erc_diff < 0)
        adopt = (not regressed) and (not contaminated) and reproducible and (conn_diff >= target_imp or comp_diff >= target_imp)

        decision_reasons: list[str] = []
        if regressed:
            decision_reasons.append("Electrical validity or component selection regressed.")
        if contaminated:
            decision_reasons.append("Test-set contamination detected.")
        if not reproducible:
            decision_reasons.append("Results not reproducible.")
        if not decision_reasons and not adopt:
            decision_reasons.append(f"Improvement below target threshold ({target_imp*100:.1f}%).")

        task_count = bm.get("task_count", 0)
        summary_payload = {
            "task_count": task_count,
            "sample_size_note": f"Evaluated on {task_count} benchmark tasks; small samples carry statistical uncertainty.",
            "adoption_recommended": adopt,
            "decision_reasons": decision_reasons or ["Meets improvement and zero-regression criteria."],
            "comparison": comparison_rows,
            "base_metrics": bm,
            "trained_metrics": fm,
        }

        failure_analysis = {
            "base_failures": bm.get("failure_categories", {}),
            "trained_failures": fm.get("failure_categories", {}),
        }

        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        (self.config.reports_dir / "base_vs_finetuned.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        (self.config.reports_dir / "failure_analysis.json").write_text(json.dumps(failure_analysis, indent=2), encoding="utf-8")

        csv_path = self.config.reports_dir / "base_vs_finetuned.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["metric", "key", "base_model", "trained_model", "difference"])
            writer.writeheader()
            writer.writerows(comparison_rows)

        md_lines = [
            "# Base vs Fine-Tuned Evaluation Summary",
            "",
            f"- **Tasks evaluated:** {task_count}",
            f"- **Adoption recommended:** {adopt}",
            f"- **Note:** {summary_payload['sample_size_note']}",
            "",
            "| Metric | Base model | Trained model | Difference |",
            "|---|---|---|---|",
        ]
        for r in comparison_rows:
            md_lines.append(f"| {r['metric']} | {r['base_model']} | {r['trained_model']} | {r['difference']} |")
        (self.config.reports_dir / "evaluation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return summary_payload
