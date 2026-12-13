"""Phase 14.4–14.6 Tokenizer validation, oversized sample rejection, and assistant loss masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import TrainingEngineConfig


class TokenizationPipeline:
    """Validates tokenizer, formats samples, rejects oversized code, and masks prompt loss."""

    def __init__(self, config: TrainingEngineConfig, max_seq_length: int = 2048) -> None:
        self.config = config
        self.max_seq_length = max_seq_length

    def validate_tokenizer(self, tokenizer: Any) -> dict[str, Any]:
        """Inspect special tokens, padding, BOS/EOS, and chat template."""
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        return {
            "tokenizer_class": type(tokenizer).__name__,
            "vocab_size": getattr(tokenizer, "vocab_size", len(tokenizer)),
            "bos_token": getattr(tokenizer, "bos_token", None),
            "eos_token": getattr(tokenizer, "eos_token", None),
            "pad_token": getattr(tokenizer, "pad_token", None),
            "has_chat_template": bool(getattr(tokenizer, "chat_template", None)),
        }

    def tokenize_with_assistant_mask(
        self,
        sample: dict[str, Any],
        tokenizer: Any,
    ) -> dict[str, Any]:
        """Tokenize prompt+completion without truncating code; mask prompt tokens with -100."""
        has_template = bool(getattr(tokenizer, "chat_template", None))
        messages = sample.get("messages", [])
        if has_template and len(messages) >= 3:
            prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            prompt_text = sample.get("prompt", "")
            full_text = prompt_text + sample.get("completion", "") + (getattr(tokenizer, "eos_token", None) or "")

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > self.max_seq_length:
            return {
                "accepted": False,
                "reason": f"oversized_sample:{len(full_ids)}>{self.max_seq_length}",
                "total_tokens": len(full_ids),
                "sample_id": sample.get("sample_id"),
            }

        # Assistant-only loss masking: -100 on all prompt tokens
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        attention_mask = [1] * len(full_ids)

        return {
            "accepted": True,
            "sample_id": sample.get("sample_id"),
            "project_id": sample.get("project_id"),
            "input_ids": full_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_tokens": prompt_len,
            "assistant_tokens": len(full_ids) - prompt_len,
            "total_tokens": len(full_ids),
        }

    def process_jsonl(self, input_jsonl: Path, output_jsonl: Path, tokenizer: Any) -> dict[str, Any]:
        """Tokenize an entire prepared JSONL file and write distribution stats."""
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tok_info = self.validate_tokenizer(tokenizer)
        accepted_rows: list[dict[str, Any]] = []
        rejected_rows: list[dict[str, Any]] = []
        lengths: list[int] = []

        with input_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                res = self.tokenize_with_assistant_mask(sample, tokenizer)
                if res["accepted"]:
                    accepted_rows.append(res)
                    lengths.append(res["total_tokens"])
                else:
                    rejected_rows.append(res)

        with output_jsonl.open("w", encoding="utf-8") as fh:
            for r in accepted_rows:
                fh.write(json.dumps(r) + "\n")

        sorted_len = sorted(lengths)
        stats = {
            "input_file": input_jsonl.as_posix(),
            "output_file": output_jsonl.as_posix(),
            "tokenizer": tok_info,
            "accepted_count": len(accepted_rows),
            "rejected_count": len(rejected_rows),
            "rejected_samples": rejected_rows,
            "min_tokens": sorted_len[0] if sorted_len else 0,
            "max_tokens": sorted_len[-1] if sorted_len else 0,
            "avg_tokens": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
            "p95_tokens": sorted_len[int(0.95 * (len(sorted_len) - 1))] if sorted_len else 0,
        }
        report_path = self.config.training_data_dir / "tokenized" / f"{output_jsonl.stem}_stats.json"
        report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats
