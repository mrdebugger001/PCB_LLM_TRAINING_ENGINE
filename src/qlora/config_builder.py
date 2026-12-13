"""Phase 17 QLoRA, LoRA, optimizer, and hardware-adaptive profile configuration."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from peft import LoraConfig, TaskType


def bitsandbytes_available() -> bool:
    import torch

    return bool(torch.cuda.is_available() and importlib.util.find_spec("bitsandbytes") is not None)


def unsloth_available() -> bool:
    import torch

    return bool(torch.cuda.is_available() and importlib.util.find_spec("unsloth") is not None)


def build_bnb_config(qlora_cfg: dict[str, Any]) -> Any | None:
    """Build 4-bit NF4 BitsAndBytesConfig when enabled and supported."""
    if not qlora_cfg.get("enabled", True) or not bitsandbytes_available():
        return None
    import torch
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=int(qlora_cfg.get("bits", 4)) == 4,
        bnb_4bit_quant_type=str(qlora_cfg.get("quant_type", "nf4")),
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def resolve_model_load_kwargs(
    model_path: str | Path,
    qlora_cfg: dict[str, Any] | None = None,
    use_4bit: bool = True,
) -> tuple[dict[str, Any], bool, str]:
    """Build AutoModelForCausalLM kwargs respecting pre-quantized HF configs and Windows CUDA."""
    import torch
    from transformers import AutoConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    kwargs: dict[str, Any] = {"dtype": dtype, "use_kernels": False}

    is_prequantized = False
    try:
        auto_cfg = AutoConfig.from_pretrained(str(model_path))
        is_prequantized = getattr(auto_cfg, "quantization_config", None) is not None
    except Exception:
        is_prequantized = False

    if is_prequantized:
        kwargs["device_map"] = {"": 0} if device == "cuda" else "cpu"
        return kwargs, True, device

    bnb = build_bnb_config(qlora_cfg or {"enabled": use_4bit, "bits": 4, "quant_type": "nf4"}) if use_4bit else None
    if bnb is not None:
        kwargs["quantization_config"] = bnb
        kwargs["device_map"] = {"": 0}
        return kwargs, True, device

    return kwargs, False, device


def build_optimizer(params: list[Any], lr: float) -> Any:
    """Use PagedAdamW8bit when bitsandbytes CUDA is active, else standard AdamW."""
    import torch

    if bitsandbytes_available():
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedAdamW8bit(params, lr=lr)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr)


def build_lora_config(qlora_cfg: dict[str, Any], target_modules: list[str] | str | None = None) -> LoraConfig:
    """Construct PEFT LoraConfig from training.yaml settings."""
    mods = target_modules or qlora_cfg.get("target_modules", "all-linear")
    return LoraConfig(
        r=int(qlora_cfg.get("rank", 16)),
        lora_alpha=int(qlora_cfg.get("alpha", 32)),
        lora_dropout=float(qlora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=mods,
    )


def resolve_hardware_profile(hw_cfg: dict[str, Any], train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge hardware profile (limited_local_gpu vs larger_gpu) with training defaults."""
    profile_name = str(hw_cfg.get("profile", "limited_local_gpu"))
    profiles = hw_cfg.get("profiles", {})
    selected = profiles.get(profile_name, {})
    merged = dict(train_cfg)
    for key in (
        "max_sequence_length",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "gradient_checkpointing",
        "eval_steps",
        "dataloader_num_workers",
    ):
        if key in selected:
            merged[key] = selected[key]
    merged["active_profile"] = profile_name
    return merged
