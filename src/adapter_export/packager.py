"""Phase 20.1 & 20.4 Versioned PCB_LLM_RELEASE Adapter Packager."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import TrainingEngineConfig


class AdapterPackager:
    """Packages LoRA adapter weights, tokenizer, dataset manifest, training logs, evaluation, and SHA256SUMS."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config

    def package_release(
        self,
        base_model_path: str | Path,
        adapter_path: Path,
        run_dir: Path,
        release_name: str = "PCB_LLM_RELEASE_v1",
        dataset_manifest_path: Path | None = None,
    ) -> Path:
        release_root = self.config.adapters_dir / release_name
        model_dir = release_root / "model"
        adapter_dest = model_dir / "adapter"
        tok_dest = model_dir / "tokenizer"
        cfg_dest = model_dir / "config"
        ds_dest = release_root / "dataset"
        tr_dest = release_root / "training"
        ev_dest = release_root / "evaluation"

        for d in (adapter_dest, tok_dest, cfg_dest, ds_dest, tr_dest, ev_dest):
            d.mkdir(parents=True, exist_ok=True)

        # Copy adapter & tokenizer artifacts without altering base model
        for item in adapter_path.iterdir():
            if item.is_file() and item.name != "trainer_state.pt":
                if "tokenizer" in item.name or "vocab" in item.name or "merges" in item.name or "special_tokens" in item.name:
                    shutil.copy2(item, tok_dest / item.name)
                else:
                    shutil.copy2(item, adapter_dest / item.name)

        base_p = Path(str(base_model_path))
        base_ref = {
            "base_model_path": str(base_model_path),
            "packaged_at": datetime.now(timezone.utc).isoformat(),
        }
        if base_p.exists() and (base_p / "config.json").exists():
            shutil.copy2(base_p / "config.json", cfg_dest / "base_config.json")
            if (base_p / "tokenizer_config.json").exists():
                shutil.copy2(base_p / "tokenizer_config.json", tok_dest / "tokenizer_config.json")
        (model_dir / "base_model_reference.json").write_text(json.dumps(base_ref, indent=2), encoding="utf-8")

        # Dataset manifest
        ds_man = dataset_manifest_path or (self.config.training_data_dir / "prepared" / "circuit_generation_manifest.json")
        if ds_man.exists():
            shutil.copy2(ds_man, ds_dest / "dataset_manifest.json")
        else:
            (ds_dest / "dataset_manifest.json").write_text(json.dumps({"note": "not_generated"}, indent=2), encoding="utf-8")

        # Training config & history
        for fname in ("training_config.json", "training_history.json", "run_summary.json"):
            src_f = run_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, tr_dest / fname)

        # Evaluation reports
        for fname in ("base_vs_finetuned.json", "failure_analysis.json"):
            src_f = self.config.reports_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, ev_dest / fname)

        readme = (
            f"# {release_name}\n\n"
            f"Packaged LoRA adapter release for Autonomous PCB Design AI.\n"
            f"- Base model reference: `{base_model_path}`\n"
            f"- Source adapter: `{adapter_path.as_posix()}`\n"
        )
        (release_root / "README.md").write_text(readme, encoding="utf-8")

        # Compute SHA256SUMS.txt across all release files
        sums: list[str] = []
        for fpath in sorted(release_root.rglob("*")):
            if fpath.is_file() and fpath.name != "SHA256SUMS.txt":
                sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                rel = fpath.relative_to(release_root).as_posix()
                sums.append(f"{sha}  {rel}")
        (release_root / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
        return release_root
