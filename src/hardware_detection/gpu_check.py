"""GPU, CUDA, RAM, and disk compatibility checks."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel


class HardwareReport(BaseModel):
    cuda_available: bool
    gpu_name: str = "none"
    total_vram_gb: float = 0.0
    free_vram_gb: float = 0.0
    bf16_supported: bool = False
    fp16_supported: bool = False
    cuda_tensor_op_ok: bool = False
    system_ram_total_gb: float = 0.0
    system_ram_available_gb: float = 0.0
    disk_free_gb: float = 0.0
    healthy_for_training: bool = False
    notes: str = ""


def inspect_hardware(work_dir: Path | None = None) -> HardwareReport:
    import torch

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(str(work_dir or Path.cwd()))
    cuda_ok = torch.cuda.is_available()

    gpu_name = "none"
    total_vram = 0.0
    free_vram = 0.0
    bf16_ok = False
    fp16_ok = False
    tensor_ok = False

    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        total_vram = round(total_b / (1024 ** 3), 2)
        free_vram = round(free_b / (1024 ** 3), 2)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        fp16_ok = True
        try:
            a = torch.randn((32, 32), device="cuda")
            b = a @ a.T
            _ = float(b.sum().item())
            tensor_ok = True
        except Exception:
            tensor_ok = False

    return HardwareReport(
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        total_vram_gb=total_vram,
        free_vram_gb=free_vram,
        bf16_supported=bf16_ok,
        fp16_supported=fp16_ok,
        cuda_tensor_op_ok=tensor_ok,
        system_ram_total_gb=round(vm.total / (1024 ** 3), 2),
        system_ram_available_gb=round(vm.available / (1024 ** 3), 2),
        disk_free_gb=round(disk.free / (1024 ** 3), 2),
        healthy_for_training=cuda_ok and tensor_ok and free_vram >= 4.0,
        notes="CUDA healthy" if (cuda_ok and tensor_ok) else "CUDA unavailable or unhealthy; CPU-only mode for unit tests.",
    )
