"""Phase 20.2 Local Inference Validation for Base Model + LoRA Adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.qlora.config_builder import resolve_model_load_kwargs


class AdapterInferenceTester:
    """Loads base model and trained LoRA adapter together and verifies inference."""

    def load_model_and_adapter(
        self,
        base_model_path: str | Path,
        adapter_path: str | Path,
        use_4bit: bool = True,
    ) -> tuple[Any, Any]:
        tokenizer = AutoTokenizer.from_pretrained(str(base_model_path))
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        kwargs, is_q, device = resolve_model_load_kwargs(base_model_path, use_4bit=use_4bit)
        base = AutoModelForCausalLM.from_pretrained(str(base_model_path), **kwargs)
        if not is_q:
            base.to(device)
        model = PeftModel.from_pretrained(base, str(adapter_path))
        model.eval()
        return model, tokenizer

    def generate(self, model: Any, tokenizer: Any, prompt: str, max_new_tokens: int = 64) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Empty prompt provided to inference engine.")
        if getattr(tokenizer, "chat_template", None):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an autonomous electronic circuit design engineer. Given verified component "
                        "specifications, electrical constraints, and natural-language requirements, output valid, "
                        "deterministically connected SKiDL Python code preserving exact references, MPNs, pin numbers, "
                        "net names, and component values."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            formatted = prompt
        inputs = tokenizer(formatted, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)

    def run_validation_suite(
        self,
        base_model_path: str | Path,
        adapter_path: str | Path,
        max_new_tokens: int = 32,
    ) -> dict[str, Any]:
        model, tokenizer = self.load_model_and_adapter(base_model_path, adapter_path)

        nl_out = self.generate(model, tokenizer, "Design a 3.3V LDO voltage regulator with decoupling capacitors.", max_new_tokens)
        spec_out = self.generate(model, tokenizer, "Output CircuitSpec JSON for an I2C BME280 sensor breakout.", max_new_tokens)
        skidl_out = self.generate(model, tokenizer, "Write SKiDL Python code for a 1k/100nF RC low-pass filter.", max_new_tokens)

        invalid_handled = False
        try:
            self.generate(model, tokenizer, "   ", max_new_tokens)
        except ValueError:
            invalid_handled = True

        # Reproducibility + restart check
        del model
        model2, tok2 = self.load_model_and_adapter(base_model_path, adapter_path)
        nl_out_restart = self.generate(model2, tok2, "Design a 3.3V LDO voltage regulator with decoupling capacitors.", max_new_tokens)
        reproducible = (nl_out == nl_out_restart)

        return {
            "adapter_loaded": True,
            "nl_requirements_ok": len(nl_out) > 0,
            "circuitspec_output_ok": len(spec_out) > 0,
            "skidl_output_ok": len(skidl_out) > 0,
            "invalid_input_rejected": invalid_handled,
            "restart_and_reproducibility_ok": reproducible,
        }
