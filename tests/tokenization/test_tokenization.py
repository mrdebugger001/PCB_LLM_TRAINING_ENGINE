"""Tests 7 & 8: Assistant loss masking and oversized sample rejection."""

from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

from src.tokenization.tokenizer_pipeline import TokenizationPipeline


def test_assistant_loss_masking_and_oversized_rejection(temp_training_env, tiny_hf_model_dir: Path):
    tok = AutoTokenizer.from_pretrained(str(tiny_hf_model_dir))
    pipe = TokenizationPipeline(temp_training_env, max_seq_length=32)

    valid_sample = {
        "sample_id": "s1",
        "project_id": "p1",
        "prompt": "Design a 3.3V LDO regulator",
        "completion": 'Net("VIN") Part("Device", "R")',
        "messages": [],
    }
    res = pipe.tokenize_with_assistant_mask(valid_sample, tok)
    assert res["accepted"] is True
    assert all(lbl == -100 for lbl in res["labels"][: res["prompt_tokens"]])
    assert any(lbl != -100 for lbl in res["labels"][res["prompt_tokens"] :])

    oversized = {
        "sample_id": "s2",
        "project_id": "p2",
        "prompt": " ".join(["Design"] * 40),
        "completion": " ".join(["Part"] * 10),
        "messages": [],
    }
    res_big = pipe.tokenize_with_assistant_mask(oversized, tok)
    assert res_big["accepted"] is False
    assert "oversized_sample" in res_big["reason"]
