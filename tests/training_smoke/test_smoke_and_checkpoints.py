"""Tests 10-15: QLoRA/LoRA config, 1+ training step, gradient calculation, checkpoint save & reload."""

from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

from src.checkpoints.manager import CheckpointManager
from src.formatters.sft_builder import SftDatasetBuilder
from src.qlora.config_builder import build_bnb_config, build_lora_config
from src.smoke_testing.runner import SmokeTestRunner
from src.tokenization.tokenizer_pipeline import TokenizationPipeline
from src.training.sft_trainer import QloraSftTrainer


def test_qlora_config_smoke_train_and_resume(temp_training_env, tiny_hf_model_dir: Path):
    lora_cfg = build_lora_config({"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": "all-linear"})
    assert lora_cfg.r == 8
    _ = build_bnb_config({"enabled": True, "bits": 4, "quant_type": "nf4"})

    builder = SftDatasetBuilder(temp_training_env)
    man = builder.build_task_dataset("circuit_generation")
    tok = AutoTokenizer.from_pretrained(str(tiny_hf_model_dir))
    tok_out = temp_training_env.training_data_dir / "tokenized" / "train_tok.jsonl"
    TokenizationPipeline(temp_training_env, max_seq_length=512).process_jsonl(Path(man["files"]["train"]), tok_out, tok)

    # Run smoke test (trains 2 steps, saves, verifies checkpoint, reloads, runs inference)
    smoke_rep = SmokeTestRunner(temp_training_env).run_smoke_test(tiny_hf_model_dir, tok_out, run_id="smoke_test_01")
    assert smoke_rep["smoke_test_passed"] is True
    assert smoke_rep["trainable_params"] > 0

    # Test corrupted checkpoint detection & resume
    ckpt_mgr = CheckpointManager(temp_training_env.checkpoints_dir)
    adapter_dir = Path(smoke_rep["adapter_path"])
    assert ckpt_mgr.verify_checkpoint(adapter_dir) is True

    # Resume for 1 more step
    trainer = QloraSftTrainer(temp_training_env)
    resumed = trainer.train(tiny_hf_model_dir, tok_out, resume_from_run="smoke_test_01", max_steps_override=3)
    assert resumed["resumed_from"] is not None


def test_corrupted_checkpoint_detected(tmp_path: Path):
    mgr = CheckpointManager(tmp_path)
    ckpt = tmp_path / "run_x" / "step_1"
    ckpt.mkdir(parents=True)
    weights = ckpt / "adapter_model.safetensors"
    weights.write_bytes(b"clean_weights")
    mgr.write_checkpoint_meta(ckpt, step=1, loss=1.0)
    assert mgr.verify_checkpoint(ckpt) is True

    # Corrupt file
    weights.write_bytes(b"corrupted_weights")
    assert mgr.verify_checkpoint(ckpt) is False
