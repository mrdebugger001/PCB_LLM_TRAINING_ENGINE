"""Hardware resource estimator for QLoRA training configurations."""

from __future__ import annotations

from pydantic import BaseModel

from src.hardware_detection.gpu_check import HardwareReport
from src.model_registry.inspector import ModelInspectionReport


class ResourceEstimate(BaseModel):
    quantized_weights_gb: float
    lora_adapter_gb: float
    optimizer_gb: float
    activations_gb: float
    kv_cache_gb: float
    dataloader_ram_gb: float
    temp_storage_gb: float
    total_estimated_vram_gb: float
    classification: str  # LOCAL_SUPPORTED | LOCAL_LIMITED | CLOUD_RECOMMENDED | UNSUPPORTED


def estimate_resources(
    model: ModelInspectionReport,
    hw: HardwareReport,
    bits: int = 4,
    lora_rank: int = 16,
    batch_size: int = 1,
    seq_len: int = 1024,
) -> ResourceEstimate:
    params = model.parameter_count_approx or 1_000_000_000
    bytes_per_param = bits / 8.0
    weights_gb = (params * bytes_per_param) / (1024 ** 3)
    lora_params = max(1_000_000, int(params * 0.005 * (lora_rank / 16)))
    adapter_gb = (lora_params * 2) / (1024 ** 3)
    optimizer_gb = (lora_params * 8) / (1024 ** 3)
    activations_gb = (batch_size * seq_len * 0.0004)
    kv_cache_gb = (batch_size * seq_len * 0.0002)
    total_vram = round(weights_gb + adapter_gb + optimizer_gb + activations_gb + kv_cache_gb + 0.5, 2)

    if not hw.cuda_available:
        cls = "CLOUD_RECOMMENDED"
    elif total_vram <= hw.free_vram_gb * 0.75:
        cls = "LOCAL_SUPPORTED"
    elif total_vram <= hw.free_vram_gb * 0.95:
        cls = "LOCAL_LIMITED"
    elif total_vram <= hw.total_vram_gb * 1.5:
        cls = "CLOUD_RECOMMENDED"
    else:
        cls = "UNSUPPORTED"

    return ResourceEstimate(
        quantized_weights_gb=round(weights_gb, 3),
        lora_adapter_gb=round(adapter_gb, 3),
        optimizer_gb=round(optimizer_gb, 3),
        activations_gb=round(activations_gb, 3),
        kv_cache_gb=round(kv_cache_gb, 3),
        dataloader_ram_gb=0.5,
        temp_storage_gb=2.0,
        total_estimated_vram_gb=total_vram,
        classification=cls,
    )
