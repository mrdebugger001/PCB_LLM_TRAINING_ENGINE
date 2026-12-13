"""Tests 1-3: Model identification, GGUF detection, tokenizer loading, GPU & resource checks."""

from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

from src.compatibility.estimator import estimate_resources
from src.hardware_detection.gpu_check import inspect_hardware
from src.model_registry.inspector import inspect_model


def test_original_model_identification_and_tokenizer(tiny_hf_model_dir: Path):
    rep = inspect_model(tiny_hf_model_dir)
    assert rep.checkpoint_format == "hf_safetensors"
    assert rep.model_architecture == "LlamaForCausalLM"
    assert rep.qlora_compatible is True
    assert rep.vocab_size is not None

    tok = AutoTokenizer.from_pretrained(str(tiny_hf_model_dir))
    assert tok.pad_token is not None


def test_gguf_flagged_as_not_qlora_compatible(tmp_path: Path):
    gguf_dir = tmp_path / "gguf_model"
    gguf_dir.mkdir()
    (gguf_dir / "model-q4_k_m.gguf").write_bytes(b"GGUF")
    rep = inspect_model(gguf_dir)
    assert rep.checkpoint_format == "gguf"
    assert rep.qlora_compatible is False


def test_ollama_store_inspection_if_present():
    ollama_dir = Path("C:/Users/rudra/.ollama/models")
    if ollama_dir.exists():
        rep = inspect_model(ollama_dir)
        assert rep.checkpoint_format == "ollama_model_store"
        assert rep.qlora_compatible is False
        assert rep.parameter_count_approx is not None
        assert rep.recommended_training_checkpoint is not None


def test_gpu_detection_and_resource_estimator(tiny_hf_model_dir: Path):
    hw = inspect_hardware()
    assert hw.system_ram_total_gb > 0
    assert hw.disk_free_gb > 0
    m_rep = inspect_model(tiny_hf_model_dir)
    est = estimate_resources(m_rep, hw, bits=4, lora_rank=16, batch_size=1, seq_len=512)
    assert est.classification in {"LOCAL_SUPPORTED", "LOCAL_LIMITED", "CLOUD_RECOMMENDED", "UNSUPPORTED"}
