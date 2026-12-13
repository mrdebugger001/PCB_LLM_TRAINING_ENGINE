"""Consumes verified datasets and manifests from PCB_DATA_ENGINE."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class DataEngineLoader:
    """Reads exported manifests and JSONL collections from PCB_DATA_ENGINE."""

    DATASET_DIRS = {
        "component_intelligence": "components/components.jsonl",
        "schematic_and_circuit": "schematics/schematics.jsonl",
        "pcb_layout_and_routing": "pcb_layout/pcb_layout.jsonl",
        "analog_and_spice": "analog/analog.jsonl",
        "error_and_repair": "repair/repair.jsonl",
        "natural_language_annotations": "annotations/annotations.jsonl",
        "evaluation_collection": "evaluation/evaluation.jsonl",
    }

    EXTERNAL_SKIDL_REL = Path("data/datasets/external/skidl_generation/skidl_generation.jsonl")
    EXTERNAL_SKIDL_MANIFEST_REL = Path("manifests/external/external_skidl_generation_manifest.json")
    V3_ROOT_REL = Path("data/datasets/v3_boards")
    V3_MANIFEST_REL = Path("data/datasets/v3_boards/abae_v3_manifest.json")
    OVERALL_QUALITY_REPORT_REL = Path("reports/overall_dataset_quality_report.json")
    ABAE_COMPLETION_REPORT_REL = Path("reports/abae_v3_completion_report.json")

    def __init__(self, data_engine_root: Path) -> None:
        self.root = data_engine_root

    @staticmethod
    def verify_sha256(file_path: Path, expected_sha: str | None) -> bool:
        if not expected_sha or not file_path.exists():
            return False
        return compute_sha256(file_path).lower() == str(expected_sha).strip().lower()

    def load_external_skidl_manifest(self) -> dict[str, Any]:
        p = self.root / self.EXTERNAL_SKIDL_MANIFEST_REL
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def load_external_skidl_generation(self) -> list[dict[str, Any]]:
        p = self.root / self.EXTERNAL_SKIDL_REL
        if not p.exists():
            return []
        with p.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def load_v3_manifest(self) -> dict[str, Any]:
        p = self.root / self.V3_MANIFEST_REL
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def load_v3_task_records(self, task_id: str) -> list[dict[str, Any]]:
        p = self.root / self.V3_ROOT_REL / "sft_tasks" / task_id / f"{task_id}.jsonl"
        if not p.exists():
            return []
        with p.open("r", encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    def load_sealed_board_benchmark(self) -> list[dict[str, Any]]:
        p = self.root / self.V3_ROOT_REL / "sealed_board_benchmark" / "sealed_board_benchmark.jsonl"
        if not p.exists():
            return []
        with p.open("r", encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    def load_overall_quality_report(self) -> dict[str, Any]:
        p = self.root / self.OVERALL_QUALITY_REPORT_REL
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def load_abae_completion_report(self) -> dict[str, Any]:
        p = self.root / self.ABAE_COMPLETION_REPORT_REL
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def load_manifest(self, dataset_id: str) -> dict[str, Any]:
        mpath = self.root / "manifests" / f"{dataset_id}_manifest.json"
        if not mpath.exists():
            return {}
        return json.loads(mpath.read_text(encoding="utf-8"))

    def verify_manifest_hashes(self, dataset_id: str) -> bool:
        manifest = self.load_manifest(dataset_id)
        if not manifest:
            return False
        rel = self.DATASET_DIRS.get(dataset_id)
        if not rel:
            return False
        jsonl_path = self.root / "data" / "datasets" / rel
        if not jsonl_path.exists():
            return False
        expected = manifest.get("sha256_hashes", {}).get(jsonl_path.name)
        if expected and compute_sha256(jsonl_path) != expected:
            return False
        return True

    def load_jsonl(self, dataset_id: str) -> list[dict[str, Any]]:
        rel = self.DATASET_DIRS.get(dataset_id)
        if not rel:
            raise KeyError(f"Unknown dataset_id: {dataset_id}")
        jsonl_path = self.root / "data" / "datasets" / rel
        if not jsonl_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
