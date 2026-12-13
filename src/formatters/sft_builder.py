"""Phase 14 SFT dataset builder for independent tasks (Task A, B, C) and chat formatting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.config import TrainingEngineConfig
from src.dataset_loader.loader import DataEngineLoader
from src.training_readiness.auditor import TrainingReadinessAuditor

SYSTEM_PROMPT_CIRCUIT_GEN = (
    "You are an autonomous electronic circuit design engineer. Given verified component "
    "specifications, electrical constraints, and natural-language requirements, output valid, "
    "deterministically connected SKiDL Python code preserving exact references, MPNs, pin numbers, "
    "net names, and component values."
)

SYSTEM_PROMPT_REQ_UNDERSTANDING = (
    "You are an electronics requirements analyst. Convert the natural-language circuit "
    "requirements into a canonical CircuitSpec JSON object without inventing specifications."
)

SYSTEM_PROMPT_INTERPRETATION = (
    "You are an electronic circuit reviewer. Produce a concise, auditable engineering "
    "explanation grounded strictly in the provided CircuitIR."
)

GENERAL_PYTHON_SAMPLES = [
    {
        "prompt": "Write a Python function `calc_rc_cutoff(r_ohms: float, c_farads: float) -> float` that returns the -3dB RC cutoff frequency in Hz.",
        "completion": "import math\n\ndef calc_rc_cutoff(r_ohms: float, c_farads: float) -> float:\n    if r_ohms <= 0 or c_farads <= 0:\n        raise ValueError('Resistance and capacitance must be positive')\n    return 1.0 / (2.0 * math.pi * r_ohms * c_farads)\n",
    },
    {
        "prompt": "Write a Python function `voltage_divider(vin: float, r_top: float, r_bot: float) -> float` returning Vout.",
        "completion": "def voltage_divider(vin: float, r_top: float, r_bot: float) -> float:\n    if r_top < 0 or r_bot <= 0:\n        raise ValueError('Invalid resistor values')\n    return vin * (r_bot / (r_top + r_bot))\n",
    },
]


def render_skidl_from_ir(ir: dict[str, Any]) -> str:
    """Render deterministic SKiDL code from verified CircuitIR preserving exact refs/MPNs/pins/nets."""
    project_name = ir.get("project_name", "Circuit")
    project_id = ir.get("project_id", "circuit")
    lines = [
        f'"""SKiDL circuit for {project_name} ({project_id})."""',
        "from skidl import Part, Net, generate_netlist",
        "",
        "def build_circuit():",
    ]
    for net in ir.get("nets", []):
        nname = net.get("net_name", "NET")
        nvar = _safe_var(f"net_{nname}")
        lines.append(f'    {nvar} = Net("{nname}")')
    lines.append("")
    for comp in ir.get("components", []):
        ref = comp.get("ref", "U1")
        val = comp.get("value", "")
        lib_id = comp.get("kicad_lib_id", "Device:R")
        lib = lib_id.split(":")[0] if ":" in lib_id else "Device"
        sym = lib_id.split(":")[1] if ":" in lib_id else (val or "R")
        fp = comp.get("footprint_id", "")
        cvar = _safe_var(f"part_{ref}")
        lines.append(f'    {cvar} = Part("{lib}", "{sym}", ref="{ref}", value="{val}", footprint="{fp}")')
    lines.append("")
    for conn in ir.get("connections", []):
        nvar = _safe_var(f"net_{conn.get('net_name', 'NET')}")
        fvar = _safe_var(f"part_{conn.get('from_ref', 'U1')}")
        tvar = _safe_var(f"part_{conn.get('to_ref', 'U1')}")
        lines.append(f'    {nvar} += {fvar}["{conn.get("from_pin", "1")}"], {tvar}["{conn.get("to_pin", "1")}"]')
    lines.extend(["", 'if __name__ == "__main__":', "    build_circuit()", "    generate_netlist()"])
    return "\n".join(lines) + "\n"


def _safe_var(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    if cleaned and cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned or "item"


class SftDatasetBuilder:
    """Builds separated, traceable SFT splits for Tasks A, B, and C."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.loader = DataEngineLoader(config.get_data_engine_root())
        self.auditor = TrainingReadinessAuditor(config)

    def build_task_dataset(
        self,
        task: str = "circuit_generation",
        include_general_mix: bool = False,
        general_ratio: float | None = None,
    ) -> dict[str, Any]:
        if task not in {"circuit_generation", "requirements_understanding", "circuit_interpretation"}:
            raise ValueError(f"Unsupported task: {task}")

        ds_cfg = self.config.load_yaml("dataset.yaml")
        g_ratio = float(general_ratio if general_ratio is not None else ds_cfg.get("general_ratio", 0.30))

        # Audit first so only verified, permitted, non-leaked canonical records enter
        audit = self.auditor.audit(mode=str(ds_cfg.get("readiness_mode", "SMOKE_TEST")))
        rejected_ids = {r["project_id"] for r in audit.get("rejected_details", [])}

        schematics = self.loader.load_jsonl("schematic_and_circuit")
        annotations = {a["project_id"]: a for a in self.loader.load_jsonl("natural_language_annotations")}
        eval_rows = self.loader.load_jsonl("evaluation_collection")
        sealed_eval_ids = {r.get("project_id") for r in eval_rows}

        splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
        family_ids: set[str] = set()

        for row in schematics:
            pid = row.get("project_id", "")
            split = row.get("partition_split", "train")
            if pid in rejected_ids or pid in sealed_eval_ids or split == "evaluation":
                continue
            if split not in splits:
                split = "train"

            ir = row.get("circuit_ir") or {}
            ann = annotations.get(pid, {})
            sample = self._format_example(task, row, ir, ann)
            splits[split].append(sample)
            family_ids.add(row.get("family_id", pid))

        # Optional configurable domain/general mix (strictly into train split only)
        if include_general_mix and splits["train"] and g_ratio > 0:
            n_dom = len(splits["train"])
            n_gen = max(1, int(round(n_dom * (g_ratio / max(0.01, 1.0 - g_ratio)))))
            for idx in range(n_gen):
                g_item = GENERAL_PYTHON_SAMPLES[idx % len(GENERAL_PYTHON_SAMPLES)]
                splits["train"].append({
                    "sample_id": f"gen_py_{idx}",
                    "project_id": f"general_python_{idx}",
                    "family_id": "general_python_instruction",
                    "source_id": "internal_mit_python",
                    "task": "general_python_instruction",
                    "messages": [
                        {"role": "system", "content": "You are a helpful Python engineering assistant."},
                        {"role": "user", "content": g_item["prompt"]},
                        {"role": "assistant", "content": g_item["completion"]},
                    ],
                    "prompt": g_item["prompt"],
                    "completion": g_item["completion"],
                })

        prep_dir = self.config.training_data_dir / "prepared"
        prep_dir.mkdir(parents=True, exist_ok=True)
        out_files: dict[str, str] = {}
        fingerprints: dict[str, str] = {}

        for sp_name, items in splits.items():
            out_path = prep_dir / f"{task}_{sp_name}.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for item in items:
                    fh.write(json.dumps(item) + "\n")
            out_files[sp_name] = out_path.as_posix()
            fingerprints[sp_name] = hashlib.sha256(out_path.read_bytes()).hexdigest()

        manifest = {
            "task": task,
            "include_general_mix": include_general_mix,
            "counts": {k: len(v) for k, v in splits.items()},
            "family_ids": sorted(family_ids),
            "sealed_eval_leakage_checked": True,
            "sealed_eval_count_excluded": len(sealed_eval_ids),
            "files": out_files,
            "sha256_fingerprints": fingerprints,
        }
        (prep_dir / f"{task}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def _format_example(
        self,
        task: str,
        row: dict[str, Any],
        ir: dict[str, Any],
        ann: dict[str, Any],
    ) -> dict[str, Any]:
        pid = row["project_id"]
        spec = ir.get("spec") or {}
        comps_desc = [
            {
                "ref": c.get("ref"),
                "mpn": c.get("mpn"),
                "value": c.get("value"),
                "package": c.get("package"),
                "footprint": c.get("footprint_id"),
            }
            for c in ir.get("components", [])
        ]

        if task == "circuit_generation":
            sys_msg = SYSTEM_PROMPT_CIRCUIT_GEN
            user_msg = (
                f"Requirements: {ann.get('prompt_text', '')}\n"
                f"CircuitSpec: {json.dumps(spec)}\n"
                f"Verified Components: {json.dumps(comps_desc)}"
            )
            assistant_msg = render_skidl_from_ir(ir)
        elif task == "requirements_understanding":
            sys_msg = SYSTEM_PROMPT_REQ_UNDERSTANDING
            user_msg = ann.get("prompt_text", "")
            assistant_msg = json.dumps(spec, indent=2)
        else:
            sys_msg = SYSTEM_PROMPT_INTERPRETATION
            user_msg = f"CircuitIR: {json.dumps({'components': comps_desc, 'nets': ir.get('nets', [])})}"
            assistant_msg = ann.get("explanation_text", "")

        return {
            "sample_id": f"{task}_{pid}",
            "project_id": pid,
            "family_id": row.get("family_id", pid),
            "source_id": row.get("source_id", "unknown"),
            "task": task,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
            "prompt": f"{sys_msg}\n\nUser:\n{user_msg}\n\nAssistant:\n",
            "completion": assistant_msg,
        }
