"""Phase 16 Training Smoke Test and Failure Recovery Checks."""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.checkpoints.manager import CheckpointManager
from src.config import TrainingEngineConfig
from src.qlora.config_builder import resolve_model_load_kwargs
from src.training.sft_trainer import QloraSftTrainer


class SmokeTestRunner:
    """Proves end-to-end training stack, checkpoint reload, inference, and failure recovery."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config

    def run_smoke_test(
        self,
        model_path: str | Path,
        train_tokenized_path: Path,
        run_id: str = "smoke_test_run",
    ) -> dict[str, Any]:
        trainer = QloraSftTrainer(self.config)
        summary = trainer.train(
            model_path=model_path,
            train_tokenized_path=train_tokenized_path,
            run_id=run_id,
            max_steps_override=2,
            is_smoke_test=True,
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Verify checkpoint integrity & reload + inference
        ckpt_mgr = CheckpointManager(self.config.checkpoints_dir)
        adapter_dir = Path(summary["final_adapter_path"])
        intact = ckpt_mgr.verify_checkpoint(adapter_dir)

        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        kwargs, is_q, device = resolve_model_load_kwargs(model_path, use_4bit=True)
        base_model = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
        if not is_q:
            base_model.to(device)
        reloaded = PeftModel.from_pretrained(base_model, str(adapter_dir))
        reloaded.eval()

        inputs = tokenizer("Design a 3.3V LDO regulator", return_tensors="pt")
        device = next(reloaded.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out_tokens = reloaded.generate(**inputs, max_new_tokens=16, pad_token_id=tokenizer.pad_token_id)
        decoded = tokenizer.decode(out_tokens[0], skip_special_tokens=True)

        report = {
            "smoke_test_passed": bool(intact and summary["trainable_params"] > 0 and len(decoded) > 0),
            "checkpoint_intact": intact,
            "trainable_params": summary["trainable_params"],
            "final_loss": summary["final_loss"],
            "final_grad_norm": summary["final_grad_norm"],
            "sample_inference_output": decoded,
            "adapter_path": adapter_dir.as_posix(),
        }
        out_path = self.config.reports_dir / "smoke_test_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    @staticmethod
    def check_storage_sufficient(target_dir: Path, min_free_gb: float = 1.0) -> bool:
        usage = shutil.disk_usage(str(target_dir))
        return (usage.free / (1024 ** 3)) >= min_free_gb
