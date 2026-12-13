"""Shared pytest fixtures for PCB_LLM_TRAINING_ENGINE."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from src.config import TrainingEngineConfig


@pytest.fixture()
def temp_training_env(tmp_path: Path) -> TrainingEngineConfig:
    """Create an isolated TrainingEngineConfig pointing at the real PCB_DATA_ENGINE."""
    cfg = TrainingEngineConfig(root_dir=tmp_path)
    real_configs = Path(__file__).resolve().parent.parent / "configs"
    for item in real_configs.glob("*.yaml"):
        dest = cfg.configs_dir / item.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(item.read_text(encoding="utf-8"), encoding="utf-8")

    # Point data_engine_root to the actual PCB_DATA_ENGINE sibling workspace
    real_data_engine = Path(__file__).resolve().parent.parent.parent / "PCB_DATA_ENGINE"
    ds_yaml = cfg.configs_dir / "dataset.yaml"
    txt = ds_yaml.read_text(encoding="utf-8").replace("../PCB_DATA_ENGINE", real_data_engine.as_posix())
    ds_yaml.write_text(txt, encoding="utf-8")

    eval_yaml = cfg.configs_dir / "evaluation.yaml"
    etxt = eval_yaml.read_text(encoding="utf-8").replace("../PCB_DATA_ENGINE", real_data_engine.as_posix())
    eval_yaml.write_text(etxt, encoding="utf-8")

    cfg.ensure_directories()
    return cfg


@pytest.fixture(scope="session")
def tiny_hf_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny offline HuggingFace Safetensors Llama model & tokenizer for deterministic testing."""
    model_dir = tmp_path_factory.mktemp("tiny_llama")

    vocab_tokens = [
        "<pad>", "<s>", "</s>", "<unk>",
        "Design", "a", "3.3V", "LDO", "regulator", "with", "decoupling", "capacitors.",
        "from", "skidl", "import", "Part,", "Net,", "generate_netlist",
        "def", "build_circuit():", "net", "=", 'Net("VIN")', 'Part("Device",', '"R")',
        "Requirements:", "CircuitSpec:", "Verified", "Components:", "User:", "Assistant:",
        "Output", "JSON", "for", "an", "I2C", "BME280", "sensor", "breakout.",
        "Write", "SKiDL", "Python", "code", "1k/100nF", "RC", "low-pass", "filter.",
    ]
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    fast_tok.save_pretrained(str(model_dir))

    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(cfg)
    model.save_pretrained(str(model_dir), safe_serialization=True)
    return model_dir
