"""Tests 16-18: Baseline vs trained evaluation, inference after reload, and adapter export integrity."""

from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

from src.adapter_export.packager import AdapterPackager
from src.evaluation.comparator import AdapterEvaluator
from src.formatters.sft_builder import SftDatasetBuilder
from src.inference.tester import AdapterInferenceTester
from src.smoke_testing.runner import SmokeTestRunner
from src.tokenization.tokenizer_pipeline import TokenizationPipeline


def test_evaluation_inference_and_export_integrity(temp_training_env, tiny_hf_model_dir: Path):
    builder = SftDatasetBuilder(temp_training_env)
    man = builder.build_task_dataset("circuit_generation")
    tok = AutoTokenizer.from_pretrained(str(tiny_hf_model_dir))
    tok_out = temp_training_env.training_data_dir / "tokenized" / "train_tok.jsonl"
    TokenizationPipeline(temp_training_env, max_seq_length=512).process_jsonl(Path(man["files"]["train"]), tok_out, tok)

    smoke_rep = SmokeTestRunner(temp_training_env).run_smoke_test(tiny_hf_model_dir, tok_out, run_id="eval_run")
    adapter_path = Path(smoke_rep["adapter_path"])

    # Inference test (Task 20.2)
    inf_rep = AdapterInferenceTester().run_validation_suite(tiny_hf_model_dir, adapter_path, max_new_tokens=12)
    assert inf_rep["adapter_loaded"] is True
    assert inf_rep["invalid_input_rejected"] is True
    assert inf_rep["restart_and_reproducibility_ok"] is True

    # Base vs Finetuned comparison (Task 19)
    evaluator = AdapterEvaluator(temp_training_env)
    comp = evaluator.compare(
        base_generate_fn=lambda p: "invalid output",
        trained_generate_fn=lambda p: 'from skidl import Part, Net\nNet("VIN")\nNet("VOUT")\nNet("GND")\nPart("Device", "R", ref="R1", value="10k")\nPart("Device", "C", ref="C1", value="100nF")',
        model_id=str(tiny_hf_model_dir),
        adapter_path=str(adapter_path),
    )
    assert comp["adoption_recommended"] is True
    assert (temp_training_env.reports_dir / "base_vs_finetuned.csv").exists()
    assert (temp_training_env.reports_dir / "evaluation_summary.md").exists()

    # Release packaging + SHA256SUMS verification (Task 20.4)
    run_dir = temp_training_env.experiments_dir / "smoke_test" / "eval_run"
    rel_dir = AdapterPackager(temp_training_env).package_release(tiny_hf_model_dir, adapter_path, run_dir)
    assert (rel_dir / "model" / "base_model_reference.json").exists()
    assert (rel_dir / "dataset" / "dataset_manifest.json").exists()
    assert (rel_dir / "training" / "training_config.json").exists()
    assert (rel_dir / "evaluation" / "base_vs_finetuned.json").exists()
    assert (rel_dir / "SHA256SUMS.txt").exists()
