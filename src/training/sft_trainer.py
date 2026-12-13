"""Phase 17 QLoRA/LoRA SFT Training Engine with checkpoint save, resume, and provenance."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.checkpoints.manager import CheckpointManager
from src.config import TrainingEngineConfig
from src.model_registry.inspector import inspect_model
from src.monitoring.tracker import TrainingMonitor
from src.qlora.config_builder import (
    bitsandbytes_available,
    build_lora_config,
    build_optimizer,
    resolve_hardware_profile,
    resolve_model_load_kwargs,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_tokenized_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                if "input_ids" not in row or "labels" not in row:
                    raise ValueError(f"Invalid tokenized row in {path}: missing input_ids or labels")
                rows.append(row)
    return rows


class QloraSftTrainer:
    """Reproducible QLoRA/LoRA trainer that preserves base model and supports resume."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.ckpt_mgr = CheckpointManager(config.checkpoints_dir)

    def train(
        self,
        model_path: str | Path,
        train_tokenized_path: Path,
        val_tokenized_path: Path | None = None,
        run_id: str | None = None,
        max_steps_override: int | None = None,
        resume_from_run: str | None = None,
        is_smoke_test: bool = False,
    ) -> dict[str, Any]:
        qlora_cfg = self.config.load_yaml("training.yaml").get("qlora", {})
        train_cfg_raw = self.config.load_yaml("training.yaml").get("training", {})
        hw_cfg = self.config.load_yaml("hardware.yaml")
        train_cfg = resolve_hardware_profile(hw_cfg, train_cfg_raw)

        seed = int(train_cfg.get("seed", 42))
        _set_seed(seed)

        run_id = resume_from_run or run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        base_exp_dir = self.config.experiments_dir / ("smoke_test" if is_smoke_test else "sft_runs")
        run_dir = base_exp_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        run_ckpt_root = self.config.checkpoints_dir / run_id
        run_ckpt_root.mkdir(parents=True, exist_ok=True)

        m_rep = inspect_model(model_path)
        if not m_rep.qlora_compatible:
            rec = f" Recommended HuggingFace training checkpoint: {m_rep.recommended_training_checkpoint}" if m_rep.recommended_training_checkpoint else ""
            raise ValueError(
                f"Model '{model_path}' has format '{m_rep.checkpoint_format}' which is not QLoRA-compatible.{rec}"
            )

        train_rows = _load_tokenized_jsonl(train_tokenized_path)
        if not train_rows:
            raise ValueError(f"No training examples found in {train_tokenized_path}")
        random.Random(seed).shuffle(train_rows)
        val_rows = _load_tokenized_jsonl(val_tokenized_path) if (val_tokenized_path and val_tokenized_path.exists()) else []

        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs, is_quantized_4bit, device = resolve_model_load_kwargs(model_path, qlora_cfg, use_4bit=bool(qlora_cfg.get("enabled", True)))
        base_model = AutoModelForCausalLM.from_pretrained(str(model_path), **model_kwargs)
        if is_quantized_4bit:
            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)))
        else:
            base_model.to(device)
            if train_cfg.get("gradient_checkpointing", True):
                if hasattr(base_model, "activation_checkpointing_enable"):
                    base_model.activation_checkpointing_enable()
                elif hasattr(base_model, "gradient_checkpointing_enable"):
                    base_model.gradient_checkpointing_enable()

        start_step = 0
        resume_ckpt: Path | None = None
        if resume_from_run:
            resume_ckpt = self.ckpt_mgr.get_latest_valid_checkpoint(resume_from_run)
            if resume_ckpt is not None:
                peft_model = PeftModel.from_pretrained(base_model, str(resume_ckpt), is_trainable=True)
                meta = json.loads((resume_ckpt / "checkpoint_meta.json").read_text(encoding="utf-8"))
                start_step = int(meta.get("step", 0))
            else:
                lora_cfg = build_lora_config(qlora_cfg)
                peft_model = get_peft_model(base_model, lora_cfg)
        else:
            lora_cfg = build_lora_config(qlora_cfg)
            peft_model = get_peft_model(base_model, lora_cfg)

        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())

        # Save initial state checkpoint
        init_ckpt = run_ckpt_root / "step_0_initial"
        if not init_ckpt.exists():
            peft_model.save_pretrained(str(init_ckpt))
            self.ckpt_mgr.write_checkpoint_meta(init_ckpt, step=0, loss=0.0, tag="initial")

        lr = float(train_cfg.get("learning_rate", 2e-4))
        epochs = int(train_cfg.get("epochs", 2))
        total_steps = max_steps_override if max_steps_override is not None else max(1, epochs * len(train_rows))
        save_steps = int(train_cfg.get("save_steps", 25))

        optimizer = build_optimizer([p for p in peft_model.parameters() if p.requires_grad], lr=lr)
        monitor = TrainingMonitor(run_dir, early_stopping_patience=int(train_cfg.get("early_stopping_patience", 3)))

        cfg_snapshot = {"model_path": str(model_path), "qlora": qlora_cfg, "training": train_cfg}
        cfg_hash = hashlib.sha256(json.dumps(cfg_snapshot, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        (run_dir / "training_config.json").write_text(json.dumps(cfg_snapshot, indent=2), encoding="utf-8")

        t0 = time.time()
        peft_model.train()
        best_val: float | None = None
        checkpoint_paths: list[str] = [init_ckpt.as_posix()]
        last_loss = 0.0
        last_grad_norm = 0.0

        for step in range(start_step + 1, total_steps + 1):
            row = train_rows[(step - 1) % len(train_rows)]
            input_ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([row["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([row["labels"]], dtype=torch.long, device=device)

            optimizer.zero_grad()
            outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], max_norm=1.0).item()
            )
            optimizer.step()

            last_loss = float(loss.item())
            last_grad_norm = grad_norm

            val_loss: float | None = None
            if val_rows and (step % max(1, min(save_steps, total_steps)) == 0 or step == total_steps):
                val_loss = self._evaluate_loss(peft_model, val_rows, device)

            ckpt_status = "none"
            if step % save_steps == 0 and step < total_steps:
                ckpt_dir = run_ckpt_root / f"step_{step}"
                peft_model.save_pretrained(str(ckpt_dir))
                self.ckpt_mgr.write_checkpoint_meta(ckpt_dir, step=step, loss=last_loss, val_loss=val_loss, tag="periodic")
                checkpoint_paths.append(ckpt_dir.as_posix())
                ckpt_status = f"saved_step_{step}"

            if val_loss is not None and (best_val is None or val_loss < best_val):
                best_val = val_loss
                best_ckpt = run_ckpt_root / "best_val"
                peft_model.save_pretrained(str(best_ckpt))
                self.ckpt_mgr.write_checkpoint_meta(best_ckpt, step=step, loss=last_loss, val_loss=val_loss, tag="best_val")
                if best_ckpt.as_posix() not in checkpoint_paths:
                    checkpoint_paths.append(best_ckpt.as_posix())

            monitor.log_step(step, total_steps, last_loss, lr, last_grad_norm, val_loss=val_loss, checkpoint_status=ckpt_status)
            if monitor.should_stop_early():
                break

        final_ckpt = run_ckpt_root / "final_adapter"
        peft_model.save_pretrained(str(final_ckpt))
        tokenizer.save_pretrained(str(final_ckpt))
        self.ckpt_mgr.write_checkpoint_meta(final_ckpt, step=step if total_steps > start_step else start_step, loss=last_loss, val_loss=best_val, tag="final")
        checkpoint_paths.append(final_ckpt.as_posix())

        del peft_model, base_model, optimizer
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        duration = round(time.time() - t0, 3)
        run_summary = {
            "run_id": run_id,
            "model_path": str(model_path),
            "config_hash": cfg_hash,
            "seed": seed,
            "quantized_4bit": is_quantized_4bit,
            "bitsandbytes_used": bitsandbytes_available() and qlora_cfg.get("enabled", True),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "resumed_from": resume_ckpt.as_posix() if resume_ckpt else None,
            "duration_seconds": duration,
            "device": device,
            "final_loss": round(last_loss, 6),
            "final_grad_norm": round(last_grad_norm, 6),
            "best_val_loss": round(best_val, 6) if best_val is not None else None,
            "checkpoint_paths": checkpoint_paths,
            "final_adapter_path": final_ckpt.as_posix(),
            "diagnostics": monitor.diagnostics,
        }
        (run_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
        return run_summary

    @staticmethod
    def _evaluate_loss(model: Any, val_rows: list[dict[str, Any]], device: str) -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for row in val_rows[:10]:
                input_ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
                attention_mask = torch.tensor([row["attention_mask"]], dtype=torch.long, device=device)
                labels = torch.tensor([row["labels"]], dtype=torch.long, device=device)
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                losses.append(float(out.loss.item()))
        model.train()
        return sum(losses) / len(losses) if losses else 0.0
