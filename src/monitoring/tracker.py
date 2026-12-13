"""Phase 18 Training Monitoring, Diagnostics, and Experiment History."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import psutil


class TrainingMonitor:
    """Tracks step metrics, GPU/RAM utilization, diagnostics, and early stopping."""

    def __init__(
        self,
        run_dir: Path,
        early_stopping_patience: int = 3,
        divergence_threshold: float = 20.0,
    ) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.run_dir / "training_history.json"
        self.early_stopping_patience = early_stopping_patience
        self.divergence_threshold = divergence_threshold
        self.steps: list[dict[str, Any]] = []
        self.diagnostics: list[str] = []
        self.start_time = time.time()
        self.best_val_loss: float | None = None
        self.no_improve_count = 0

    def log_step(
        self,
        step: int,
        total_steps: int,
        loss: float,
        lr: float,
        grad_norm: float,
        val_loss: float | None = None,
        checkpoint_status: str = "none",
    ) -> dict[str, Any]:
        import torch

        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            self.diagnostics.append(f"non_finite_metric_at_step_{step}: loss={loss}, grad_norm={grad_norm}")
        if math.isfinite(loss) and loss > self.divergence_threshold:
            self.diagnostics.append(f"loss_divergence_at_step_{step}: loss={loss}")

        if len(self.steps) >= 3:
            recent = [s["loss"] for s in self.steps[-3:]]
            if max(recent) - min(recent) < 1e-6 and abs(loss - recent[-1]) < 1e-6:
                self.diagnostics.append(f"stagnant_loss_detected_at_step_{step}")

        gpu_mem_mb = 0.0
        if torch.cuda.is_available():
            gpu_mem_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)

        elapsed = max(0.001, time.time() - self.start_time)
        steps_per_sec = step / elapsed if step > 0 else 0.0
        eta_sec = round((total_steps - step) / steps_per_sec, 2) if steps_per_sec > 0 else None

        entry = {
            "step": step,
            "total_steps": total_steps,
            "remaining_steps": max(0, total_steps - step),
            "loss": round(float(loss), 6) if math.isfinite(loss) else None,
            "val_loss": round(float(val_loss), 6) if val_loss is not None and math.isfinite(val_loss) else None,
            "learning_rate": lr,
            "grad_norm": round(float(grad_norm), 6) if math.isfinite(grad_norm) else None,
            "gpu_memory_mb": gpu_mem_mb,
            "system_ram_percent": psutil.virtual_memory().percent,
            "eta_seconds": eta_sec,
            "checkpoint_status": checkpoint_status,
        }
        self.steps.append(entry)

        if val_loss is not None and math.isfinite(val_loss):
            if self.best_val_loss is None or val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.no_improve_count = 0
            else:
                self.no_improve_count += 1

        self.save()
        return entry

    def should_stop_early(self) -> bool:
        if any("non_finite" in d or "loss_divergence" in d for d in self.diagnostics):
            return True
        return self.no_improve_count >= self.early_stopping_patience

    def save(self) -> None:
        payload = {
            "best_val_loss": self.best_val_loss,
            "diagnostics": self.diagnostics,
            "steps": self.steps,
        }
        self.history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
