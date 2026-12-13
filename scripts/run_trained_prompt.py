"""Run inference on circuit prompts and save generated SKiDL Python code to disk."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trained PCB DeepSeek LoRA adapter")
    parser.add_argument("--prompt", default=None, help="Single circuit design prompt (omit for --interactive)")
    parser.add_argument("--interactive", action="store_true", help="Keep model loaded in memory for multiple prompts")
    parser.add_argument("--adapter-path", default="adapters/PCB_LLM_RELEASE_v1/model/adapter")
    parser.add_argument("--output", default="outputs/generated_skidl.py", help="Where to save generated SKiDL file")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    print("Loading PyTorch CUDA & DeepSeek 4-bit + LoRA adapter (cold load ~20-40s)...", flush=True)
    from src.config import TrainingEngineConfig
    from src.inference.tester import AdapterInferenceTester

    cfg = TrainingEngineConfig()
    model_path = cfg.load_yaml("model.yaml")["model_path"]
    tester = AdapterInferenceTester()
    model, tok = tester.load_model_and_adapter(model_path, cfg.root_dir / args.adapter_path)
    out_path = Path(args.output) if Path(args.output).is_absolute() else (cfg.root_dir / args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("Model ready!", flush=True)

    def _run_one(p: str, target: Path) -> None:
        print("Generating...", flush=True)
        txt = tester.generate(model, tok, p, max_new_tokens=args.max_new_tokens)
        target.write_text(txt, encoding="utf-8")
        print("\n" + txt, flush=True)
        print(f"\n[Saved SKiDL file to: {target}]", flush=True)

    if args.interactive or not args.prompt:
        print("Enter a circuit prompt (or 'exit' to quit):", flush=True)
        idx = 1
        while True:
            try:
                user_prompt = input("\nPrompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_prompt or user_prompt.lower() in {"exit", "quit"}:
                break
            _run_one(user_prompt, out_path.parent / f"{out_path.stem}_{idx}{out_path.suffix}")
            idx += 1
    else:
        _run_one(args.prompt, out_path)


if __name__ == "__main__":
    main()
