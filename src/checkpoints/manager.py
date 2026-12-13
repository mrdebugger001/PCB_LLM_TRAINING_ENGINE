"""Checkpoint integrity, listing, and recovery manager."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing or corrupted."""


class CheckpointManager:
    """Manages periodic, best-val, and final LoRA checkpoints with integrity checks."""

    def __init__(self, checkpoints_root: Path) -> None:
        self.root = checkpoints_root
        self.root.mkdir(parents=True, exist_ok=True)

    def list_checkpoints(self, run_id: str | None = None) -> list[dict[str, Any]]:
        base = self.root / run_id if run_id else self.root
        if not base.exists():
            return []
        found: list[dict[str, Any]] = []
        for meta_file in sorted(base.rglob("checkpoint_meta.json")):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                data["path"] = meta_file.parent.as_posix()
                data["intact"] = self.verify_checkpoint(meta_file.parent)
                found.append(data)
            except Exception:
                found.append({"path": meta_file.parent.as_posix(), "intact": False})
        return found

    def write_checkpoint_meta(
        self,
        ckpt_dir: Path,
        step: int,
        loss: float,
        val_loss: float | None = None,
        tag: str = "periodic",
    ) -> Path:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        file_hashes: dict[str, str] = {}
        for item in sorted(ckpt_dir.iterdir()):
            if item.is_file() and item.name != "checkpoint_meta.json":
                file_hashes[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
        meta = {
            "step": step,
            "loss": loss,
            "val_loss": val_loss,
            "tag": tag,
            "file_hashes": file_hashes,
        }
        meta_path = ckpt_dir / "checkpoint_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta_path

    def verify_checkpoint(self, ckpt_dir: Path) -> bool:
        meta_path = ckpt_dir / "checkpoint_meta.json"
        if not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        hashes = meta.get("file_hashes", {})
        if not hashes:
            return False
        for fname, expected_sha in hashes.items():
            fpath = ckpt_dir / fname
            if not fpath.exists():
                return False
            actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if actual != expected_sha:
                return False
        return True

    def get_latest_valid_checkpoint(self, run_id: str) -> Path | None:
        candidates = [c for c in self.list_checkpoints(run_id) if c.get("intact")]
        if not candidates:
            return None
        candidates.sort(key=lambda c: int(c.get("step", 0)))
        return Path(candidates[-1]["path"])
