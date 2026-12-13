"""Build prepared SFT datasets (V1 legacy or Phase 21 task-aware curriculum)."""
import argparse
import json
import sys
from pathlib import Path

from src.cli.main import app


def main() -> None:
    if "--phase21" in sys.argv:
        parser = argparse.ArgumentParser(description="Build Phase 21 task-aware SFT curriculum")
        parser.add_argument("--phase21", action="store_true")
        parser.add_argument("--short-max-len", type=int, default=1536)
        parser.add_argument("--opt-max-len", type=int, default=2048)
        parser.add_argument("--long-max-len", type=int, default=4096)
        args = parser.parse_args()

        from transformers import AutoTokenizer
        from src.config import TrainingEngineConfig
        from src.formatters.phase21_curriculum import Phase21CurriculumBuilder
        from src.model_registry.inspector import resolve_hf_snapshot

        cfg = TrainingEngineConfig()
        main_cfg = cfg.load_yaml("phase21/main_training.yaml")
        model_id = main_cfg["model"]["model_id"]
        hf_rev = main_cfg["model"]["hf_revision"]
        resolved = resolve_hf_snapshot(model_id, hf_rev)
        tok = AutoTokenizer.from_pretrained(str(resolved), local_files_only=True)
        if tok.pad_token is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token

        man = Phase21CurriculumBuilder(cfg).build_all(
            tokenizer=tok,
            model_id=model_id,
            model_revision=hf_rev,
            short_max_len=args.short_max_len,
            opt_max_len=args.opt_max_len,
            long_max_len=args.long_max_len,
        )
        print(json.dumps(man, indent=2))
        return

    app(["dataset", "prepare", *sys.argv[1:]])


if __name__ == "__main__":
    main()
