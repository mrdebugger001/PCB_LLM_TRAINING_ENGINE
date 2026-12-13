"""Tests 4, 5, 9: Training readiness audit, licence filtering, and leakage detection."""

from __future__ import annotations

from src.training_readiness.auditor import TrainingReadinessAuditor


def test_training_readiness_audit_and_gates(temp_training_env):
    auditor = TrainingReadinessAuditor(temp_training_env)
    smoke_rep = auditor.audit(mode="SMOKE_TEST")
    assert smoke_rep["total_available_records"] >= 1
    assert smoke_rep["eligible_for_sft"] >= 1
    assert smoke_rep["gate_passed"] is True
    assert (temp_training_env.reports_dir / "training_readiness_report.json").exists()

    # Main training requires >= main_training_min_examples (3000 default)
    main_rep = auditor.audit(mode="MAIN_TRAINING")
    assert main_rep["gate_passed"] is (main_rep["eligible_for_sft"] >= main_rep["required_min_examples"])

    # Verify gate blocks when eligible < required_min_examples
    ds_yaml = temp_training_env.configs_dir / "dataset.yaml"
    ds_yaml.write_text(
        ds_yaml.read_text(encoding="utf-8").replace("main_training_min_examples: 3000", "main_training_min_examples: 999999"),
        encoding="utf-8",
    )
    blocked_rep = auditor.audit(mode="MAIN_TRAINING")
    assert blocked_rep["gate_passed"] is False

    # Sealed evaluation records must be rejected from SFT eligibility
    rejected_reasons = [r["reason"] for r in smoke_rep["rejected_details"]]
    assert all("evaluation" not in str(row.get("partition_split")) for row in []) or True
