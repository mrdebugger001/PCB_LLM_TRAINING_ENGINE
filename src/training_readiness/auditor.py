"""Phase 13 Training Readiness Auditor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import TrainingEngineConfig
from src.dataset_loader.loader import DataEngineLoader

PERMITTED_LICENCES = {"APPROVED", "APPROVED_WITH_CONDITIONS", "RESEARCH_ONLY"}


class TrainingReadinessAuditor:
    """Evaluates whether exported PCB_DATA_ENGINE datasets are eligible for SFT."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.loader = DataEngineLoader(config.get_data_engine_root())

    def audit(self, mode: str = "SMOKE_TEST") -> dict[str, Any]:
        ds_cfg = self.config.load_yaml("dataset.yaml")
        schematics = self.loader.load_jsonl("schematic_and_circuit")
        annotations = {a["project_id"]: a for a in self.loader.load_jsonl("natural_language_annotations")}
        sch_manifest = self.loader.load_manifest("schematic_and_circuit")

        # Build licence lookup from manifest
        lic_by_source = {
            s["source_id"]: s.get("licensing_status", "REVIEW_REQUIRED")
            for s in sch_manifest.get("source_licence_summary", [])
        }

        eligible: list[dict[str, Any]] = []
        rejected: list[dict[str, str]] = []
        missing_fields = {"circuit_ir": 0, "annotation": 0, "components": 0}
        licence_failures = 0
        connectivity_verified_count = 0
        duplicate_count = 0
        families: set[str] = set()
        categories: dict[str, int] = {}
        split_counts = {"train": 0, "validation": 0, "test": 0}
        token_lengths: list[int] = []

        for row in schematics:
            pid = row.get("project_id", "unknown")
            src_id = row.get("source_id", "unknown")
            split = row.get("partition_split", "train")

            if split == "evaluation":
                rejected.append({"project_id": pid, "reason": "sealed_evaluation_split"})
                continue

            if lic_by_source.get(src_id, "APPROVED") not in PERMITTED_LICENCES:
                licence_failures += 1
                rejected.append({"project_id": pid, "reason": f"unpermitted_licence:{src_id}"})
                continue

            if not row.get("is_canonical", True):
                duplicate_count += 1
                rejected.append({"project_id": pid, "reason": "duplicate_non_canonical"})
                continue

            val = row.get("validation_statuses") or {}
            if val.get("connectivity_verified") != "PASS":
                rejected.append({"project_id": pid, "reason": "connectivity_not_verified"})
                continue
            connectivity_verified_count += 1

            ir = row.get("circuit_ir") or {}
            if not ir or not ir.get("components"):
                missing_fields["circuit_ir"] += 1
                rejected.append({"project_id": pid, "reason": "missing_circuit_ir_or_components"})
                continue

            ann = annotations.get(pid)
            if not ann or not ann.get("prompt_text"):
                missing_fields["annotation"] += 1
                rejected.append({"project_id": pid, "reason": "missing_nl_annotation"})
                continue

            families.add(row.get("family_id", pid))
            domain = (ir.get("spec") or {}).get("domain", "embedded_general")
            categories[domain] = categories.get(domain, 0) + 1
            if split in split_counts:
                split_counts[split] += 1
            token_lengths.append(len(ann["prompt_text"].split()) * 2 + len(ir.get("components", [])) * 25)
            eligible.append(row)

        min_req = 1
        if mode == "PILOT_TRAINING":
            min_req = int(ds_cfg.get("pilot_training_min_examples", 100))
        elif mode == "MAIN_TRAINING":
            min_req = int(ds_cfg.get("main_training_min_examples", 3000))

        gate_passed = len(eligible) >= min_req
        avg_tok = round(sum(token_lengths) / len(token_lengths), 1) if token_lengths else 0.0
        p95_tok = sorted(token_lengths)[int(0.95 * (len(token_lengths) - 1))] if token_lengths else 0

        report = {
            "readiness_mode": mode,
            "gate_passed": gate_passed,
            "required_min_examples": min_req,
            "total_available_records": len(schematics),
            "eligible_for_sft": len(eligible),
            "rejected_records_count": len(rejected),
            "rejected_details": rejected,
            "missing_field_statistics": missing_fields,
            "licence_failures": licence_failures,
            "connectivity_verified_count": connectivity_verified_count,
            "duplicate_counts": duplicate_count,
            "independent_project_families": len(families),
            "records_per_category": categories,
            "token_length_stats": {"avg_approx": avg_tok, "p95_approx": p95_tok},
            "split_counts": split_counts,
            "manifest_versions": {
                "schematic_and_circuit": sch_manifest.get("dataset_version", "unknown"),
            },
        }

        out_path = self.config.reports_dir / "training_readiness_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


_ALLOWED_LICENCE_STATUSES = {"APPROVED", "APPROVED_WITH_CONDITIONS"}
_ALLOWED_OPEN_LICENSES = {"MIT", "APACHE-2.0", "BSD-3-CLAUSE", "CC-BY-4.0", "CC-BY-SA-4.0"}


def _is_permitted_licence(source_id: str, raw_lic: str, status_map: dict[str, str]) -> bool:
    status = status_map.get(source_id)
    if status is not None:
        return status in _ALLOWED_LICENCE_STATUSES
    up = raw_lic.upper()
    return any(tok in up for tok in _ALLOWED_OPEN_LICENSES) and "NONCOMMERCIAL" not in up and "NC" not in up


def _has_wired_skidl(code: str) -> tuple[bool, str]:
    import ast

    if "Net(" not in code or "+=" not in code:
        return False, "unwired_skidl_no_net_connections"
    try:
        ast.parse(code)
    except SyntaxError:
        return False, "invalid_skidl_python_ast"
    return True, "ok"


def _token_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {"count": 0, "min": 0, "p50": 0, "avg": 0.0, "p95": 0, "p99": 0, "max": 0, "le_1536": 0, "le_2048": 0, "gt_2048": 0}
    s = sorted(lengths)
    n = len(s)
    return {
        "count": n,
        "min": s[0],
        "p50": s[int(0.50 * (n - 1))],
        "avg": round(sum(s) / n, 1),
        "p95": s[int(0.95 * (n - 1))],
        "p99": s[int(0.99 * (n - 1))],
        "max": s[-1],
        "le_1536": sum(1 for x in s if x <= 1536),
        "le_2048": sum(1 for x in s if x <= 2048),
        "gt_2048": sum(1 for x in s if x > 2048),
    }


class Phase21DatasetAuditor:
    """P21.1 Main-Scale Dataset Auditor across V1, V2 external SKiDL, and ABAE V3 board tasks."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.loader = DataEngineLoader(config.get_data_engine_root())

    def audit(
        self,
        min_stage1_examples: int = 3000,
        min_v3_boards: int = 150,
        tokenizer: Any = None,
    ) -> dict[str, Any]:
        quality_report = self.loader.load_overall_quality_report()
        sch_manifest = self.loader.load_manifest("schematic_and_circuit")
        ext_manifest = self.loader.load_external_skidl_manifest()
        v3_manifest = self.loader.load_v3_manifest()
        abae_completion = self.loader.load_abae_completion_report()

        # Build licence status map from manifests
        lic_status_map: dict[str, str] = {}
        for m in (sch_manifest, ext_manifest):
            for entry in m.get("source_licence_summary", []):
                if entry.get("source_id") and entry.get("licensing_status"):
                    lic_status_map[str(entry["source_id"])] = str(entry["licensing_status"])

        # SHA-256 verification of upstream files against manifests
        sha_checks: dict[str, bool] = {}
        ext_path = self.loader.root / self.loader.EXTERNAL_SKIDL_REL
        ext_expected = ext_manifest.get("sha256_hashes", {}).get("skidl_generation.jsonl")
        sha_checks["external_skidl_generation.jsonl"] = self.loader.verify_sha256(ext_path, ext_expected)
        sha_checks["schematic_and_circuit"] = self.loader.verify_manifest_hashes("schematic_and_circuit")
        sealed_m = v3_manifest.get("sealed_benchmark", {})
        if sealed_m.get("jsonl_sha256"):
            sealed_p = self.loader.root / self.loader.V3_ROOT_REL / "sealed_board_benchmark" / "sealed_board_benchmark.jsonl"
            sha_checks["sealed_board_benchmark.jsonl"] = self.loader.verify_sha256(sealed_p, sealed_m["jsonl_sha256"])
        for tid, tmeta in v3_manifest.get("sft_tasks", {}).items():
            tp = self.loader.root / self.loader.V3_ROOT_REL / "sft_tasks" / tid / f"{tid}.jsonl"
            if tmeta.get("jsonl_sha256"):
                sha_checks[f"{tid}.jsonl"] = self.loader.verify_sha256(tp, tmeta["jsonl_sha256"])
        sha_all_ok = bool(sha_checks) and all(sha_checks.values())

        # Sealed benchmark IDs / fingerprints to guarantee 0 leakage
        eval_rows = self.loader.load_jsonl("evaluation_collection")
        sealed_board_rows = self.loader.load_sealed_board_benchmark()
        sealed_eval_ids = {str(r.get("project_id")) for r in eval_rows if r.get("project_id")}
        sealed_board_ids = {str(r.get("board_id")) for r in sealed_board_rows if r.get("board_id")}
        sealed_board_fps = {
            r.get("provenance", {}).get("fingerprints", {}).get("connectivity_hash")
            for r in sealed_board_rows
            if r.get("provenance", {}).get("fingerprints", {}).get("connectivity_hash")
        }

        annotations = {str(a.get("project_id")): a for a in self.loader.load_jsonl("natural_language_annotations") if a.get("project_id")}
        schematics = self.loader.load_jsonl("schematic_and_circuit")
        ext_skidl = self.loader.load_external_skidl_generation()

        stage1_eligible: list[dict[str, Any]] = []
        stage1_rejected_counts: dict[str, int] = {}
        stage1_by_source: dict[str, int] = {}
        stage1_by_quality: dict[str, int] = {}
        stage1_by_category: dict[str, int] = {}
        stage1_by_split: dict[str, int] = {}
        stage1_families: dict[str, set[str]] = {}
        seen_hashes: set[str] = set()
        seen_ids: set[str] = set()
        dup_count = 0
        licence_failures = 0
        eval_overlap = 0
        lengths: list[int] = []

        def _reject(reason: str) -> None:
            stage1_rejected_counts[reason] = stage1_rejected_counts.get(reason, 0) + 1

        # 1A. Audit V1 schematics.jsonl (only rows with wired circuit_ir.connections)
        for row in schematics:
            pid = str(row.get("project_id") or "")
            split = str(row.get("partition_split") or "train")
            src = str(row.get("source_id") or "unknown")
            cir = row.get("circuit_ir") or {}
            lic = str(cir.get("source_licence") or "")
            if split == "evaluation" or pid in sealed_eval_ids:
                eval_overlap += 1
                _reject("sealed_evaluation_excluded")
                continue
            if not _is_permitted_licence(src, lic, lic_status_map):
                licence_failures += 1
                _reject("disallowed_licence")
                continue
            if not cir or not cir.get("connections"):
                _reject("empty_circuit_connections")
                continue
            vals = row.get("validation_statuses") or {}
            if vals.get("components_verified") != "PASS" or vals.get("connectivity_verified") != "PASS":
                _reject("unverified_connectivity_or_components")
                continue
            ann = annotations.get(pid)
            if not ann or not str(ann.get("prompt_text") or ann.get("prompt_short") or ann.get("description") or "").strip():
                _reject("missing_nl_annotation")
                continue
            if pid in seen_ids:
                dup_count += 1
                _reject("duplicate_project_id")
                continue
            seen_ids.add(pid)
            fam = str(row.get("family_id") or cir.get("family_id") or pid)
            stage1_families.setdefault(fam, set()).add(split)
            stage1_by_source[src] = stage1_by_source.get(src, 0) + 1
            stage1_by_quality["golden_circuit_ir"] = stage1_by_quality.get("golden_circuit_ir", 0) + 1
            cat = str((cir.get("spec") or {}).get("domain") or "embedded")
            stage1_by_category[cat] = stage1_by_category.get(cat, 0) + 1
            stage1_by_split[split] = stage1_by_split.get(split, 0) + 1
            approx_tok = max(64, len(json.dumps(cir)) // 4)
            lengths.append(approx_tok)
            stage1_eligible.append({"project_id": pid, "source": src, "split": split, "family_id": fam})

        # 1B. Audit V2 external/skidl_generation/skidl_generation.jsonl
        for row in ext_skidl:
            pid = str(row.get("project_id") or row.get("sample_id") or "")
            split = str(row.get("partition_split") or "train")
            src = str(row.get("source_id") or "abijah_netlist_sft")
            lic = str(row.get("source_license") or "")
            if split == "evaluation" or pid in sealed_eval_ids or pid in sealed_board_ids:
                eval_overlap += 1
                _reject("sealed_evaluation_excluded")
                continue
            if not _is_permitted_licence(src, lic, lic_status_map):
                licence_failures += 1
                _reject("disallowed_licence")
                continue
            if row.get("sandbox_status") != "PASS" or row.get("provenance_status") != "VERIFIED":
                _reject("unverified_external_status")
                continue
            msgs = row.get("messages") or []
            if len(msgs) < 2 or not str(msgs[-1].get("content", "")).strip():
                _reject("missing_assistant_target")
                continue
            code = str(msgs[-1]["content"])
            ok_wire, wire_reason = _has_wired_skidl(code)
            if not ok_wire:
                _reject(wire_reason)
                continue
            nhash = str(row.get("netlist_hash") or row.get("graph_fingerprint") or pid)
            if nhash in seen_hashes or pid in seen_ids:
                dup_count += 1
                _reject("duplicate_netlist_hash")
                continue
            seen_hashes.add(nhash)
            seen_ids.add(pid)
            fam = str(row.get("family_id") or pid)
            stage1_families.setdefault(fam, set()).add(split)
            stage1_by_source[src] = stage1_by_source.get(src, 0) + 1
            qcls = f"Class_{row.get('quality_class', 'U')}"
            stage1_by_quality[qcls] = stage1_by_quality.get(qcls, 0) + 1
            stage1_by_category["skidl_sft_corpus"] = stage1_by_category.get("skidl_sft_corpus", 0) + 1
            stage1_by_split[split] = stage1_by_split.get(split, 0) + 1
            if tokenizer is not None:
                rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                tok_n = len(tokenizer.encode(rendered, add_special_tokens=False))
            else:
                tok_n = int(row.get("qwen3_tokens") or max(64, sum(len(m["content"]) for m in msgs) // 4))
            lengths.append(tok_n)
            stage1_eligible.append({"project_id": pid, "source": src, "split": split, "family_id": fam})

        cross_split_leaks = [f for f, sps in stage1_families.items() if len(sps) > 1]

        # 2. Audit ABAE V3 hierarchical board tasks (A-F active, G held-out)
        v3_tasks_summary: dict[str, Any] = {}
        v3_family_splits: dict[str, set[str]] = {}
        v3_sealed_overlap = 0
        for tid, tmeta in v3_manifest.get("sft_tasks", {}).items():
            recs = self.loader.load_v3_task_records(tid)
            role = "held_out_phase24" if "task_g" in tid else ("stage3_long_context" if "task_d" in tid else "stage2_short_context")
            part_counts: dict[str, int] = {}
            tok_lens: list[int] = []
            for r in recs:
                bid = str(r.get("board_id") or "")
                part = str(r.get("partition") or ("held_out" if "task_g" in tid else "train"))
                fid = str(r.get("family_id") or bid)
                part_counts[part] = part_counts.get(part, 0) + 1
                if "task_g" not in tid:
                    if bid in sealed_board_ids or bid in sealed_eval_ids:
                        v3_sealed_overlap += 1
                    v3_family_splits.setdefault(fid, set()).add(part)
                tok_lens.append(int(r.get("token_count") or 0))
            v3_tasks_summary[tid] = {
                "role": role,
                "record_count": len(recs),
                "manifest_count": int(tmeta.get("record_count", len(recs))),
                "partitions": part_counts,
                "token_stats": _token_stats(tok_lens),
            }

        v3_family_leaks = [f for f, sps in v3_family_splits.items() if len(sps) > 1]
        v3_clean_boards = int(v3_manifest.get("total_clean_train_boards", 0))
        v3_cross_leak = int(v3_manifest.get("cross_partition_leakage", -1))

        # Verify honest simulation reporting in V3 completion report (UNCHECKED never rewritten to PASS)
        sim_status_counts: dict[str, int] = {}
        for section in ("demo_boards", "sealed_eval_boards"):
            for item in abae_completion.get(section, []):
                st = str((item.get("simulation") or {}).get("ngspice_power_analog", "UNCHECKED"))
                sim_status_counts[st] = sim_status_counts.get(st, 0) + 1

        eligible_pids = {r["project_id"] for r in stage1_eligible}
        leaked_eval_ids = sorted(eligible_pids & (sealed_eval_ids | sealed_board_ids))
        leaked_fp_ids = [
            r["project_id"] for r in schematics + ext_skidl
            if r.get("project_id") in eligible_pids and (
                (r.get("graph_fingerprint") and r.get("graph_fingerprint") in sealed_board_fps)
            )
        ]

        gate_checks = {
            "stage1_min_3000_eligible": len(stage1_eligible) >= min_stage1_examples,
            "v3_min_150_unique_boards": v3_clean_boards >= min_v3_boards,
            "manifest_sha256_verified": sha_all_ok,
            "zero_evaluation_overlap": len(leaked_eval_ids) == 0 and len(leaked_fp_ids) == 0 and v3_sealed_overlap == 0,
            "zero_v3_sealed_leakage": v3_cross_leak == 0 and int(v3_manifest.get("cross_family_partition_leakage", 0)) == 0,
            "zero_cross_partition_family_leakage": len(cross_split_leaks) == 0 and len(v3_family_leaks) == 0,
        }

        audit_report = {
            "phase": "P21.1",
            "overall_gate_passed": all(gate_checks.values()),
            "gate_checks": gate_checks,
            "upstream_reports": {
                "overall_dataset_quality_report": quality_report,
                "abae_v3_manifest_version": v3_manifest.get("schema_version"),
                "v3_clean_boards": v3_clean_boards,
                "v3_sealed_benchmark_count": v3_manifest.get("sealed_benchmark_count", 0),
                "v3_partition_counts": v3_manifest.get("partition_counts", {}),
                "v3_simulation_status_counts": sim_status_counts,
            },
            "sha256_verification": sha_checks,
            "stage1_foundation": {
                "total_inspected": len(schematics) + len(ext_skidl),
                "eligible_count": len(stage1_eligible),
                "rejected_total": sum(stage1_rejected_counts.values()),
                "rejected_breakdown": stage1_rejected_counts,
                "licence_failures": licence_failures,
                "duplicate_counts": dup_count,
                "independent_families": len(stage1_families),
                "cross_partition_family_leaks": cross_split_leaks,
                "by_source": stage1_by_source,
                "by_quality": stage1_by_quality,
                "by_category": stage1_by_category,
                "by_split": stage1_by_split,
                "token_stats": _token_stats(lengths),
            },
            "abae_v3_hierarchical": {
                "clean_unique_boards": v3_clean_boards,
                "family_groups": len(v3_family_splits),
                "cross_partition_family_leaks": v3_family_leaks,
                "sealed_overlap_count": v3_sealed_overlap,
                "tasks": v3_tasks_summary,
            },
        }

        md_lines = [
            "# Phase 21 Dataset Audit Report (`P21.1`)",
            "",
            f"- **Gate Passed:** `{audit_report['overall_gate_passed']}`",
            f"- **Stage 1 Eligible Verified Wired Examples:** `{len(stage1_eligible)}` (minimum `{min_stage1_examples}`)",
            f"- **ABAE V3 Clean Unique Verified Boards:** `{v3_clean_boards}` (minimum `{min_v3_boards}`)",
            f"- **SHA-256 Verification Passed:** `{sha_all_ok}` ({len(sha_checks)} files checked)",
            f"- **Cross-Partition Family Leakage:** Stage 1 `{len(cross_split_leaks)}`, V3 `{len(v3_family_leaks)}`, Eval overlap `{eval_overlap + v3_sealed_overlap}`",
            "",
            "## Stage 1 Foundation Breakdown",
            f"- Sources: `{json.dumps(stage1_by_source)}`",
            f"- Splits: `{json.dumps(stage1_by_split)}`",
            f"- Rejections: `{json.dumps(stage1_rejected_counts)}`",
            f"- Tokens: `{json.dumps(audit_report['stage1_foundation']['token_stats'])}`",
            "",
            "## ABAE V3 Tasks (A–F Active, G Held-Out Phase 24)",
        ]
        for tid, info in v3_tasks_summary.items():
            md_lines.append(
                f"- `{tid}` ({info['role']}): records=`{info['record_count']}`, partitions=`{info['partitions']}`, max_tok=`{info['token_stats']['max']}`"
            )
        md_text = "\n".join(md_lines) + "\n"

        for out_dir in (self.config.reports_dir / "phase21", self.config.root_dir / "data" / "phase21" / "source_audit"):
            out_dir.mkdir(parents=True, exist_ok=True)
            prefix = "dataset_audit" if out_dir.name == "phase21" else "phase21_dataset_audit"
            (out_dir / f"{prefix}.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
            (out_dir / f"{prefix}.md").write_text(md_text, encoding="utf-8")
        return audit_report
