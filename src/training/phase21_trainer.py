"""P21.4–P21.8 Adaptive QLoRA Trainer, Memory Manager, Resumable State & Stage 3 Preflight."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

from src.checkpoints.manager import CheckpointError, CheckpointManager
from src.compatibility.estimator import estimate_resources
from src.config import TrainingEngineConfig
from src.hardware_detection.gpu_check import inspect_hardware
from src.model_registry.inspector import inspect_model, resolve_hf_snapshot
from src.qlora.config_builder import build_lora_config, build_optimizer, resolve_model_load_kwargs


def _load_tokenized_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _to_batch_tensors(rows: list[dict[str, Any]], pad_token_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    max_len = max(len(r["input_ids"]) for r in rows)
    ids_list, mask_list, lbl_list = [], [], []
    for r in rows:
        cur = len(r["input_ids"])
        pad_n = max_len - cur
        ids_list.append(r["input_ids"] + [pad_token_id] * pad_n)
        mask_list.append(r["attention_mask"] + [0] * pad_n)
        lbl_list.append(r["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(ids_list, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(mask_list, dtype=torch.long, device=device),
        "labels": torch.tensor(lbl_list, dtype=torch.long, device=device),
    }


def _resolve_core_and_lm_head(peft_model: Any) -> tuple[Any, Any] | None:
    """Resolve underlying transformer core and frozen lm_head for memory-safe chunked CE loss."""
    base = getattr(peft_model, "base_model", None)
    inner = getattr(base, "model", None) if base is not None else peft_model
    if inner is None:
        inner = peft_model
    core = getattr(inner, "model", None)
    lm_head = getattr(inner, "lm_head", None)
    if core is None or lm_head is None:
        return None
    if any(getattr(p, "requires_grad", False) for p in lm_head.parameters()):
        return None
    return core, lm_head


def _prepare_model_for_qlora_training(base_model: Any, is_quantized: bool) -> Any:
    """Enable gradient checkpointing while keeping bf16 embeddings/lm_head on 8GB CUDA GPUs."""
    if is_quantized:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            for p in base_model.parameters():
                p.requires_grad = False
            if hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
            return base_model
        return prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    return base_model


def _forward_and_backward_step(
    peft_model: Any,
    batch: dict[str, torch.Tensor],
    grad_accum: int,
    chunk_size: int = 128,
) -> float:
    """Compute cross-entropy over non-masked tokens in small lm_head chunks before backward pass."""
    pair = _resolve_core_and_lm_head(peft_model)
    if pair is None:
        outputs = peft_model(**batch)
        raw_loss = outputs.loss
        loss_val = float(raw_loss.item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss detected: {loss_val}")
        (raw_loss / max(1, grad_accum)).backward()
        return loss_val

    core, lm_head = pair
    h = core(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).last_hidden_state
    shift_h = h[:, :-1, :]
    shift_l = batch["labels"][:, 1:]
    valid = shift_l != -100
    vh = shift_h[valid]
    vl = shift_l[valid]
    total_toks = int(vh.shape[0])
    if total_toks == 0:
        (h.sum() * 0.0).backward()
        return 0.0

    # Compute chunked cross-entropy gradients outside the transformer graph so only [<=128, vocab] logits exist at once.
    vh_grad = torch.zeros_like(vh)
    total_loss_sum = 0.0
    scale = float(total_toks * max(1, grad_accum))
    for s in range(0, total_toks, chunk_size):
        e = min(s + chunk_size, total_toks)
        vh_sub = vh[s:e].detach().requires_grad_(True)
        logits_c = lm_head(vh_sub).float()
        ce_sum = torch.nn.functional.cross_entropy(logits_c, vl[s:e], reduction="sum")
        total_loss_sum += float(ce_sum.detach().item())
        (g_chunk,) = torch.autograd.grad(ce_sum / scale, vh_sub)
        vh_grad[s:e] = g_chunk
        del vh_sub, logits_c, ce_sum, g_chunk

    loss_val = total_loss_sum / float(total_toks)
    if not math.isfinite(loss_val):
        raise RuntimeError(f"Non-finite loss detected: {loss_val}")
    vh.backward(vh_grad)
    return loss_val


def _evaluate_val_loss(
    model: Any,
    val_rows: list[dict[str, Any]],
    pad_token_id: int,
    device: torch.device,
    max_eval: int = 24,
) -> float | None:
    if not val_rows:
        return None
    subset = val_rows[:max_eval]
    model.eval()
    pair = _resolve_core_and_lm_head(model)
    losses: list[float] = []
    with torch.no_grad():
        for r in subset:
            batch = _to_batch_tensors([r], pad_token_id, device)
            if pair is None:
                out = model(**batch)
                losses.append(float(out.loss.item()))
            else:
                core, lm_head = pair
                h = core(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                ).last_hidden_state
                shift_h = h[:, :-1, :]
                shift_l = batch["labels"][:, 1:]
                valid = shift_l != -100
                vh = shift_h[valid]
                vl = shift_l[valid]
                total_toks = int(vh.shape[0])
                if total_toks == 0:
                    losses.append(0.0)
                else:
                    loss_sum = 0.0
                    for s in range(0, total_toks, 128):
                        e = min(s + 128, total_toks)
                        logits_c = lm_head(vh[s:e]).float()
                        loss_sum += float(
                            torch.nn.functional.cross_entropy(logits_c, vl[s:e], reduction="sum").item()
                        )
                    losses.append(loss_sum / float(total_toks))
    model.train()
    return round(sum(losses) / len(losses), 6) if losses else None


def _save_full_checkpoint(
    ckpt_mgr: CheckpointManager,
    peft_model: Any,
    optimizer: Any,
    scheduler: Any,
    ckpt_dir: Path,
    step: int,
    micro_step: int,
    loss: float,
    val_loss: float | None,
    best_val_loss: float | None,
    tag: str,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(ckpt_dir))
    state = {
        "step": step,
        "micro_step": micro_step,
        "best_val_loss": best_val_loss,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    torch.save(state, ckpt_dir / "trainer_state.pt")
    return ckpt_mgr.write_checkpoint_meta(ckpt_dir, step=step, loss=loss, val_loss=val_loss, tag=tag)


class Phase21AdaptiveTrainer:
    """Hardware-adaptive QLoRA trainer with gradient accumulation, LR scheduling, VRAM guards, and exact resume."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config

    def assess_runtime_profile(
        self,
        model_path: str | Path | None = None,
        requested_seq_len: int = 1536,
        requested_batch: int = 1,
        requested_accum: int = 8,
    ) -> dict[str, Any]:
        hw = inspect_hardware(self.config.root_dir)
        main_cfg = self.config.load_yaml("phase21/main_training.yaml")
        lora_cfg = main_cfg.get("lora", {})
        m_rep = inspect_model(model_path or main_cfg.get("model", {}).get("model_id", "unknown"))
        res_est = estimate_resources(
            m_rep,
            hw,
            bits=4,
            lora_rank=int(lora_cfg.get("rank", 8)),
            batch_size=requested_batch,
            seq_len=requested_seq_len,
        )
        # Adapt batch/accum cleanly to local 8GB vs larger GPU
        micro_bs = requested_batch if (not hw.cuda_available or hw.free_vram_gb >= 14.0) else 1
        grad_accum = requested_accum
        return {
            "hardware": hw.model_dump(),
            "resource_estimate": res_est.model_dump(),
            "selected_micro_batch_size": micro_bs,
            "selected_gradient_accumulation_steps": grad_accum,
            "gradient_checkpointing": True,
            "precision": "bf16" if hw.bf16_supported else "fp16",
        }

    def train_stage(
        self,
        model_id_or_path: str | Path,
        train_tokenized_path: Path,
        val_tokenized_path: Path | None,
        run_id: str,
        stage_cfg: dict[str, Any],
        main_cfg: dict[str, Any],
        init_adapter_path: Path | None = None,
        resume_from_run: str | None = None,
        max_micro_steps_override: int | None = None,
        is_smoke_test: bool = False,
        simulate_oom_at_step: int | None = None,
        use_4bit: bool = True,
    ) -> dict[str, Any]:
        seed = int(stage_cfg.get("seed", main_cfg.get("seed", 42)))
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        train_rows = _load_tokenized_jsonl(train_tokenized_path)
        if not train_rows:
            raise ValueError(f"Empty or invalid tokenized training dataset: {train_tokenized_path}")
        val_rows = _load_tokenized_jsonl(val_tokenized_path) if (val_tokenized_path and val_tokenized_path.exists()) else []

        hf_rev = main_cfg.get("model", {}).get("hf_revision")
        resolved_model = resolve_hf_snapshot(model_id_or_path, hf_rev)
        local_only = Path(str(resolved_model)).exists()

        profile = self.assess_runtime_profile(
            model_path=resolved_model,
            requested_seq_len=int(stage_cfg.get("max_sequence_length", 1536)),
            requested_batch=int(stage_cfg.get("micro_batch_size", 1)),
            requested_accum=int(stage_cfg.get("gradient_accumulation_steps", 8)),
        )
        grad_accum = int(profile["selected_gradient_accumulation_steps"])
        micro_bs = int(profile["selected_micro_batch_size"])

        run_dir = self.config.root_dir / "runs" / "phase21" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_root = self.config.root_dir / "checkpoints" / "phase21"
        ckpt_mgr = CheckpointManager(ckpt_root)
        run_ckpt_dir = ckpt_root / run_id

        # Optional priority expansion strictly using stage config (no duplicate fabrication outside config weighting)
        golden_mult = int(stage_cfg.get("golden_priority_multiplier", 1))
        class_a_mult = int(stage_cfg.get("class_a_priority_multiplier", 1))
        expanded_rows: list[dict[str, Any]] = []
        for r in train_rows:
            qt = str(r.get("quality_tier") or "")
            mult = golden_mult if qt == "golden_circuit_ir" else (class_a_mult if qt == "Class_A" else 1)
            expanded_rows.extend([r] * mult)
        rng = random.Random(seed)
        rng.shuffle(expanded_rows)

        epochs = int(stage_cfg.get("epochs", 1))
        schedule_rows = expanded_rows * epochs
        cfg_max_steps = stage_cfg.get("max_steps")
        total_micro_steps = max_micro_steps_override if max_micro_steps_override is not None else (
            int(cfg_max_steps) if cfg_max_steps else len(schedule_rows)
        )
        total_micro_steps = max(1, min(total_micro_steps, len(schedule_rows)))
        schedule_rows = schedule_rows[:total_micro_steps]
        total_opt_steps = max(1, math.ceil(total_micro_steps / grad_accum))

        tokenizer = AutoTokenizer.from_pretrained(str(resolved_model), local_files_only=local_only)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        kwargs, is_quantized, device = resolve_model_load_kwargs(resolved_model, use_4bit=use_4bit)
        if local_only:
            kwargs["local_files_only"] = True
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        base_model = AutoModelForCausalLM.from_pretrained(str(resolved_model), **kwargs)
        if not is_quantized:
            base_model.to(device)
        base_model = _prepare_model_for_qlora_training(base_model, is_quantized=is_quantized)
        if hasattr(base_model, "config"):
            base_model.config.use_cache = False

        resume_ckpt: Path | None = None
        if resume_from_run:
            resume_ckpt = ckpt_mgr.get_latest_valid_checkpoint(resume_from_run)
            if resume_ckpt is None:
                raise CheckpointError(f"No intact checkpoint found for run_id={resume_from_run}")

        lora_cfg_dict = main_cfg.get("lora", {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]})
        if resume_ckpt is not None:
            peft_model = PeftModel.from_pretrained(base_model, str(resume_ckpt), is_trainable=True)
        elif init_adapter_path is not None and init_adapter_path.exists():
            peft_model = PeftModel.from_pretrained(base_model, str(init_adapter_path), is_trainable=True)
        else:
            peft_model = get_peft_model(base_model, build_lora_config(lora_cfg_dict))

        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        frozen_params = sum(p.numel() for p in peft_model.parameters() if not p.requires_grad)
        if trainable_params <= 0:
            raise RuntimeError("No trainable LoRA parameters detected.")

        lr = float(stage_cfg.get("learning_rate", 1.5e-4))
        optimizer = build_optimizer([p for p in peft_model.parameters() if p.requires_grad], lr=lr)
        warmup_steps = max(0, int(round(float(stage_cfg.get("warmup_ratio", 0.08)) * total_opt_steps)))
        scheduler = get_scheduler(
            name=str(stage_cfg.get("lr_scheduler", "cosine")),
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_opt_steps,
        )

        start_micro = 0
        opt_step = 0
        best_val_loss: float | None = None
        history_steps: list[dict[str, Any]] = []
        prior_consumed: list[str] = []
        if resume_ckpt is not None and (resume_ckpt / "trainer_state.pt").exists():
            st = torch.load(resume_ckpt / "trainer_state.pt", map_location="cpu")
            optimizer.load_state_dict(st["optimizer"])
            if st.get("scheduler") is not None:
                scheduler.load_state_dict(st["scheduler"])
            start_micro = int(st.get("micro_step", 0))
            opt_step = int(st.get("step", 0))
            best_val_loss = st.get("best_val_loss")
            prior_run_dir = self.config.root_dir / "runs" / "phase21" / str(resume_from_run)
            hist_file = prior_run_dir / "training_history.json"
            if hist_file.exists():
                history_steps = json.loads(hist_file.read_text(encoding="utf-8")).get("steps", [])
            samp_file = prior_run_dir / "sampled_examples.json"
            if samp_file.exists():
                prior_consumed = json.loads(samp_file.read_text(encoding="utf-8"))

        # Save initial reference checkpoint when starting fresh
        ckpt_paths: list[str] = []
        if start_micro == 0:
            init_ckpt = run_ckpt_dir / "step_0_initial"
            _save_full_checkpoint(ckpt_mgr, peft_model, optimizer, scheduler, init_ckpt, 0, 0, 0.0, None, None, "initial")
            ckpt_paths.append(init_ckpt.as_posix())

        save_every = max(1, int(stage_cfg.get("save_steps", 40)))
        eval_every = max(1, int(stage_cfg.get("eval_steps", 40)))
        eval_max = int(stage_cfg.get("eval_max_samples", 24))
        max_grad_norm = float(stage_cfg.get("max_grad_norm", 1.0))
        patience = int(stage_cfg.get("early_stopping_patience", 4))
        no_improve = 0
        stop_reason = "completed"
        consumed_samples: list[str] = list(prior_consumed)
        max_alloc_mb = 0.0
        t_start = time.time()
        last_loss = 0.0
        last_gnorm = 0.0
        model_device = next(peft_model.parameters()).device

        peft_model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0

        for idx in range(start_micro, total_micro_steps):
            row = schedule_rows[idx]
            consumed_samples.append(str(row.get("sample_id") or idx))
            t_step0 = time.time()
            try:
                if simulate_oom_at_step is not None and (idx + 1) == simulate_oom_at_step:
                    raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM for recovery gate test")

                batch = _to_batch_tensors([row], pad_id, model_device)
                step_loss = _forward_and_backward_step(peft_model, batch, grad_accum=grad_accum)
                accum_loss += step_loss
                accum_count += 1
                del batch

                is_boundary = ((idx + 1) % grad_accum == 0) or ((idx + 1) == total_micro_steps)
                ckpt_tag = "none"
                val_loss: float | None = None

                if is_boundary:
                    grad_norm_val = float(
                        torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], max_grad_norm).item()
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    opt_step += 1
                    last_loss = round(accum_loss / max(1, accum_count), 6)
                    last_gnorm = round(grad_norm_val, 6)
                    accum_loss = 0.0
                    accum_count = 0

                    if not is_smoke_test and val_rows and (opt_step % eval_every == 0 or (idx + 1) == total_micro_steps):
                        val_loss = _evaluate_val_loss(peft_model, val_rows, pad_id, model_device, max_eval=eval_max)
                        if val_loss is not None:
                            if best_val_loss is None or val_loss < best_val_loss:
                                best_val_loss = val_loss
                                no_improve = 0
                                best_dir = run_ckpt_dir / "best_val"
                                _save_full_checkpoint(ckpt_mgr, peft_model, optimizer, scheduler, best_dir, opt_step, idx + 1, last_loss, val_loss, best_val_loss, "best_val")
                                ckpt_paths.append(best_dir.as_posix())
                                ckpt_tag = "best_val"
                            else:
                                no_improve += 1

                    if (opt_step % save_every == 0) or (idx + 1) == total_micro_steps:
                        p_dir = run_ckpt_dir / f"opt_step_{opt_step}"
                        _save_full_checkpoint(ckpt_mgr, peft_model, optimizer, scheduler, p_dir, opt_step, idx + 1, last_loss, val_loss, best_val_loss, "periodic")
                        ckpt_paths.append(p_dir.as_posix())
                        ckpt_tag = "periodic" if ckpt_tag == "none" else ckpt_tag

                    cur_lr = float(scheduler.get_last_lr()[0]) if scheduler is not None else lr
                    alloc_mb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
                    max_alloc_mb = max(max_alloc_mb, alloc_mb)
                    entry = {
                        "opt_step": opt_step,
                        "micro_step": idx + 1,
                        "total_micro_steps": total_micro_steps,
                        "loss": last_loss,
                        "val_loss": val_loss,
                        "learning_rate": cur_lr,
                        "grad_norm": last_gnorm,
                        "peak_gpu_memory_mb": alloc_mb,
                        "system_ram_percent": psutil.virtual_memory().percent,
                        "step_seconds": round(time.time() - t_step0, 2),
                        "checkpoint_status": ckpt_tag,
                    }
                    history_steps.append(entry)
                    (run_dir / "training_history.json").write_text(
                        json.dumps({"best_val_loss": best_val_loss, "steps": history_steps}, indent=2),
                        encoding="utf-8",
                    )
                    print(
                        f"  [stage={stage_cfg.get('stage')}] opt_step={opt_step}/{total_opt_steps} "
                        f"micro={idx + 1}/{total_micro_steps} loss={last_loss:.4f} val={val_loss} "
                        f"lr={cur_lr:.2e} vram={alloc_mb:.0f}MB dt={entry['step_seconds']}s",
                        flush=True,
                    )

                    if not is_smoke_test and no_improve >= patience:
                        stop_reason = f"early_stopping_patience_{patience}"
                        break

            except torch.cuda.OutOfMemoryError as exc:
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                em_dir = run_ckpt_dir / f"emergency_oom_micro_{idx}"
                _save_full_checkpoint(ckpt_mgr, peft_model, optimizer, scheduler, em_dir, opt_step, idx, last_loss, None, best_val_loss, "emergency_oom")
                ckpt_paths.append(em_dir.as_posix())
                stop_reason = f"controlled_stop_cuda_oom: {exc}"
                break

        final_dir = run_ckpt_dir / "final_adapter"
        _save_full_checkpoint(ckpt_mgr, peft_model, optimizer, scheduler, final_dir, opt_step, min(total_micro_steps, len(consumed_samples)), last_loss, None, best_val_loss, "final")
        ckpt_paths.append(final_dir.as_posix())

        # Determine selected best adapter directory (best_val if present, else final_adapter)
        best_val_dir = run_ckpt_dir / "best_val"
        selected_dir = best_val_dir if (best_val_dir.exists() and ckpt_mgr.verify_checkpoint(best_val_dir)) else final_dir

        summary = {
            "phase": "21",
            "run_id": run_id,
            "stage": stage_cfg.get("stage", "custom"),
            "model_id": main_cfg.get("model", {}).get("model_id", str(model_id_or_path)),
            "hf_revision": hf_rev,
            "init_adapter_path": init_adapter_path.as_posix() if init_adapter_path else None,
            "resumed_from_checkpoint": resume_ckpt.as_posix() if resume_ckpt else None,
            "seed": seed,
            "quantized_4bit": is_quantized,
            "trainable_params": trainable_params,
            "frozen_base_params": frozen_params,
            "micro_steps_executed": len(consumed_samples),
            "optimizer_steps_executed": opt_step,
            "gradient_accumulation_steps": grad_accum,
            "duration_seconds": round(time.time() - t_start, 2),
            "peak_gpu_memory_mb": max_alloc_mb,
            "final_loss": last_loss,
            "final_grad_norm": last_gnorm,
            "best_val_loss": best_val_loss,
            "stop_reason": stop_reason,
            "selected_adapter_path": selected_dir.as_posix(),
            "final_adapter_path": final_dir.as_posix(),
            "checkpoints": ckpt_paths,
            "sampled_sample_count": len(consumed_samples),
            "hardware_profile": profile,
        }
        (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (run_dir / "sampled_examples.json").write_text(json.dumps(consumed_samples, indent=2), encoding="utf-8")

        del peft_model, base_model, optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return summary

    def run_stage3_preflight(
        self,
        model_id_or_path: str | Path,
        task_d_train_tokenized: Path,
        stage3_cfg: dict[str, Any],
        main_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        """P21.8: Run an actual 4,096-token QLoRA forward/backward + checkpoint memory preflight test."""
        target_seq = int(stage3_cfg.get("max_sequence_length", 4096))
        max_allowed_gb = float(stage3_cfg.get("max_allowed_peak_vram_gb", 7.75))
        rows = _load_tokenized_jsonl(task_d_train_tokenized)
        hw = inspect_hardware(self.config.root_dir)

        report: dict[str, Any] = {
            "phase": "P21.8",
            "target_sequence_length": target_seq,
            "task_d_train_examples": len(rows),
            "gpu_name": hw.gpu_name,
            "total_vram_gb": hw.total_vram_gb,
            "free_vram_gb_before": hw.free_vram_gb,
            "max_allowed_peak_vram_gb": max_allowed_gb,
            "status": "UNCHECKED",
        }
        if not torch.cuda.is_available() or not rows:
            report["status"] = "DEFERRED_HARDWARE_LIMIT"
            report["reason"] = "CUDA unavailable or empty Task D dataset"
            out_p = self.config.reports_dir / "phase21" / "stage3_preflight_report.json"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report

        hf_rev = main_cfg.get("model", {}).get("hf_revision")
        resolved = resolve_hf_snapshot(model_id_or_path, hf_rev)
        local_only = Path(str(resolved)).exists()

        tok = AutoTokenizer.from_pretrained(str(resolved), local_files_only=local_only)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

        # Build exact 4,096-token tensor from longest real Task D example
        longest = max(rows, key=lambda r: len(r["input_ids"]))
        cur_len = len(longest["input_ids"])
        pad_n = max(0, target_seq - cur_len)
        sample_4096 = {
            "input_ids": (longest["input_ids"] + [pad_id] * pad_n)[:target_seq],
            "attention_mask": (longest["attention_mask"] + [0] * pad_n)[:target_seq],
            "labels": (longest["labels"] + [-100] * pad_n)[:target_seq],
        }

        kwargs, is_q, device = resolve_model_load_kwargs(resolved, use_4bit=True)
        if local_only:
            kwargs["local_files_only"] = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        peft_model = None
        base_model = None
        opt = None
        try:
            base_model = AutoModelForCausalLM.from_pretrained(str(resolved), **kwargs)
            base_model = _prepare_model_for_qlora_training(base_model, is_quantized=is_q)
            if hasattr(base_model, "config"):
                base_model.config.use_cache = False
            peft_model = get_peft_model(base_model, build_lora_config(main_cfg.get("lora", {})))
            peft_model.train()
            opt = build_optimizer([p for p in peft_model.parameters() if p.requires_grad], lr=5e-5)

            mdev = next(peft_model.parameters()).device
            batch = _to_batch_tensors([sample_4096], pad_id, mdev)
            t0 = time.time()
            loss_val = _forward_and_backward_step(peft_model, batch, grad_accum=1)
            opt.step()
            opt.zero_grad(set_to_none=True)
            elapsed = round(time.time() - t0, 2)
            peak_gb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)

            fits_safely = (peak_gb <= max_allowed_gb) and (elapsed <= 45.0)
            report.update({
                "forward_backward_ok": True,
                "loss": round(loss_val, 4),
                "step_seconds_at_4096": elapsed,
                "peak_vram_gb": peak_gb,
                "fits_within_physical_vram_limit": peak_gb <= max_allowed_gb,
                "status": "LOCAL_SUPPORTED" if fits_safely else "DEFERRED_HARDWARE_LIMIT",
                "reason": (
                    "Fits safely within RTX 4060 memory and latency budget"
                    if fits_safely
                    else f"4096-token peak CUDA memory ({peak_gb} GB > {max_allowed_gb} GB physical budget / WDDM spill, {elapsed}s/step); deferring Stage 3 while preserving intact 4096-token dataset."
                ),
            })
        except torch.cuda.OutOfMemoryError as exc:
            report.update({
                "forward_backward_ok": False,
                "status": "DEFERRED_HARDWARE_LIMIT",
                "reason": f"CUDA OOM at {target_seq} tokens: {exc}",
            })
        finally:
            del peft_model, base_model, opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out_p = self.config.reports_dir / "phase21" / "stage3_preflight_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
