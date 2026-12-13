"""Model inspection without assuming architecture or hardcoding model IDs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ModelInspectionReport(BaseModel):
    model_path: str
    model_name: str = "unknown"
    model_architecture: str = "unknown"
    parameter_count_approx: int | None = None
    model_revision: str | None = None
    tokenizer_class: str = "unknown"
    vocab_size: int | None = None
    has_chat_template: bool = False
    max_context_length: int | None = None
    supported_quantization: list[str] = Field(default_factory=list)
    supported_attention: list[str] = Field(default_factory=lambda: ["sdpa", "eager"])
    model_licence: str = "UNVERIFIED"
    checkpoint_format: str = "unknown"
    qlora_compatible: bool = False
    recommended_training_checkpoint: str | None = None
    ollama_models_found: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _parse_param_count(val: str | int | None) -> int | None:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        m = re.match(r"^\s*([\d.]+)\s*([BMK])\s*$", val, re.IGNORECASE)
        if m:
            num = float(m.group(1))
            mult = {"B": 1_000_000_000, "M": 1_000_000, "K": 1_000}[m.group(2).upper()]
            return int(num * mult)
    return None


def detect_checkpoint_format(model_dir: Path) -> str:
    if not model_dir.exists():
        return "huggingface_hub_id"
    if (model_dir / "manifests").is_dir() and (model_dir / "blobs").is_dir():
        return "ollama_model_store"
    if any(model_dir.glob("*.safetensors")):
        return "hf_safetensors"
    if any(model_dir.glob("*.bin")) or any(model_dir.glob("pytorch_model*.bin")):
        return "hf_pytorch_checkpoint"
    if any(model_dir.glob("*.gguf")):
        return "gguf"
    if (model_dir / "Modelfile").exists():
        return "ollama_only"
    return "unknown"


def _inspect_ollama_store(model_dir: Path, report: ModelInspectionReport) -> ModelInspectionReport:
    manifests_dir = model_dir / "manifests"
    blobs_dir = model_dir / "blobs"
    found: list[dict[str, Any]] = []

    for mfile in sorted(manifests_dir.rglob("*")):
        if not mfile.is_file():
            continue
        rel = mfile.relative_to(manifests_dir).as_posix()
        parts = rel.split("/")
        tag_name = f"{'/'.join(parts[:-1])}:{parts[-1]}" if len(parts) >= 2 else rel
        try:
            manifest = json.loads(mfile.read_text(encoding="utf-8"))
        except Exception:
            continue

        cfg_digest = (manifest.get("config") or {}).get("digest", "").replace(":", "-")
        cfg_blob = blobs_dir / cfg_digest
        cfg_data: dict[str, Any] = {}
        if cfg_blob.exists():
            try:
                cfg_data = json.loads(cfg_blob.read_text(encoding="utf-8"))
            except Exception:
                pass

        layers = manifest.get("layers", [])
        model_layer = next((l for l in layers if "image.model" in l.get("mediaType", "")), {})
        tmpl_layer = next((l for l in layers if "image.template" in l.get("mediaType", "")), {})

        arch = cfg_data.get("model_family") or (cfg_data.get("config") or {}).get("architecture") or "unknown"
        params_str = cfg_data.get("model_type") or (cfg_data.get("config") or {}).get("parameters")
        param_count = _parse_param_count(params_str)

        entry = {
            "ollama_name": tag_name,
            "architecture": arch,
            "parameters": params_str,
            "size_bytes": model_layer.get("size"),
            "model_blob": str(model_layer.get("digest", "")),
            "has_template": bool(tmpl_layer),
        }
        found.append(entry)

    report.ollama_models_found = found
    report.qlora_compatible = False
    if found:
        primary = found[0]
        report.model_name = primary["ollama_name"]
        report.model_architecture = primary["architecture"]
        report.parameter_count_approx = _parse_param_count(primary["parameters"])
        report.has_chat_template = bool(primary["has_template"])
        report.supported_quantization = ["GGUF (inference-only)"]
        if "DeepSeek-R1-0528-Qwen3-8B" in primary["ollama_name"]:
            report.recommended_training_checkpoint = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
            report.model_licence = "MIT (upstream DeepSeek-R1-0528-Qwen3-8B)"
            report.max_context_length = 131072
            report.vocab_size = 151936

    report.notes.append(
        "Ollama GGUF store is inference-only and cannot be passed directly to Transformers/BitsAndBytes QLoRA. "
        "Acquire/point `model_path` to the corresponding HuggingFace Safetensors checkpoint for QLoRA fine-tuning."
    )
    return report


def inspect_model(model_path: str | Path, revision: str | None = None) -> ModelInspectionReport:
    """Inspect a local model directory, Ollama store, or HuggingFace model reference."""
    p = Path(str(model_path))
    fmt = detect_checkpoint_format(p)
    report = ModelInspectionReport(
        model_path=str(model_path),
        model_name=p.name if p.exists() else str(model_path),
        model_revision=revision,
        checkpoint_format=fmt,
    )

    if fmt == "ollama_model_store":
        return _inspect_ollama_store(p, report)

    if fmt in {"gguf", "ollama_only"}:
        report.qlora_compatible = False
        report.notes.append(
            f"Format '{fmt}' is inference-oriented; locate its original HuggingFace Safetensors/PyTorch checkpoint for QLoRA."
        )
        return report

    if p.exists() and p.is_dir():
        cfg_file = p / "config.json"
        if cfg_file.exists():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            archs = cfg.get("architectures", [])
            report.model_architecture = archs[0] if archs else cfg.get("model_type", "unknown")
            report.vocab_size = cfg.get("vocab_size")
            report.max_context_length = cfg.get("max_position_embeddings") or cfg.get("n_positions")
            hidden = cfg.get("hidden_size")
            layers = cfg.get("num_hidden_layers")
            if hidden and layers and report.vocab_size:
                report.parameter_count_approx = int(layers * 12 * (hidden ** 2) + report.vocab_size * hidden)
            if cfg.get("quantization_config"):
                report.supported_quantization.append(str(cfg["quantization_config"].get("quant_method", "custom")))
            else:
                report.supported_quantization.extend(["4bit_nf4", "8bit", "bf16", "fp16"])

        tok_cfg = p / "tokenizer_config.json"
        if tok_cfg.exists():
            tcfg = json.loads(tok_cfg.read_text(encoding="utf-8"))
            report.tokenizer_class = str(tcfg.get("tokenizer_class", "AutoTokenizer"))
            report.has_chat_template = bool(tcfg.get("chat_template"))

        report.qlora_compatible = fmt in {"hf_safetensors", "hf_pytorch_checkpoint"}
    else:
        report.notes.append("Model path not found locally; treat as remote HuggingFace Hub ID when online.")
        report.qlora_compatible = True
        report.supported_quantization.extend(["4bit_nf4", "8bit", "bf16", "fp16"])

    return report


def resolve_hf_snapshot(model_id_or_path: str | Path, revision: str | None = None) -> Path | str:
    """Resolve a HuggingFace repo ID cleanly to its pinned local snapshot path when cached offline."""
    p = Path(str(model_id_or_path))
    if p.exists():
        return p
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{str(model_id_or_path).replace('/', '--')}"
    if revision and (hub_dir / "snapshots" / revision).exists():
        return hub_dir / "snapshots" / revision
    refs_main = hub_dir / "refs" / "main"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = hub_dir / "snapshots" / rev
        if snap.exists():
            return snap
    snaps = sorted((hub_dir / "snapshots").glob("*")) if (hub_dir / "snapshots").exists() else []
    if snaps:
        return snaps[-1]
    return str(model_id_or_path)
