"""P21.3 Task-Aware Multi-Stage SFT Curriculum Builder & Exact Tokenization."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import TrainingEngineConfig
from src.dataset_loader.loader import DataEngineLoader, compute_sha256
from src.training_readiness.auditor import (
    Phase21DatasetAuditor,
    _has_wired_skidl,
    _is_permitted_licence,
    _token_stats,
)


SYSTEM_CIRCUIT_GEN = (
    "You are an autonomous electronic circuit design engineer. Given verified component "
    "specifications, electrical constraints, and natural-language requirements, output valid, "
    "deterministically connected SKiDL Python code preserving exact references, MPNs, pin numbers, "
    "net names, and component values."
)

STAGE2_TASK_MAP: dict[str, str] = {
    "task_a": "task_a_board_spec",
    "task_b": "task_b_power_tree",
    "task_c": "task_c_signal_map",
    "task_e": "task_e_hierarchical_schematic",
    "task_f": "task_f_layout_constraints",
}

STAGE3_TASK_MAP: dict[str, str] = {
    "task_d": "task_d_circuit_ir_skidl",
}

HELD_OUT_TASK_MAP: dict[str, str] = {
    "task_g": "task_g_design_review_repair",
}


def _safe_var(prefix: str, text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in str(text))
    return f"{prefix}_{cleaned}".strip("_")


def circuit_ir_to_canonical_messages(row: dict[str, Any], ann: dict[str, Any]) -> list[dict[str, str]]:
    """Build canonical [system, user, assistant] SKiDL training messages from verified wired CircuitIR."""
    cir = row["circuit_ir"]
    pid = str(cir.get("project_id") or row.get("project_id"))
    pname = str(cir.get("project_name") or row.get("project_name") or pid)
    spec = cir.get("spec") or {}
    comps = cir.get("components") or []
    nets = cir.get("nets") or []
    conns = cir.get("connections") or []

    rail_names = ", ".join(str(n.get("net_name")) for n in nets)
    comp_brief = ", ".join(
        f"{c.get('ref')} ({c.get('mpn') or c.get('value')}, {c.get('package') or 'SMD'})"
        for c in comps
    )
    comp_json = json.dumps(
        [
            {
                "ref": c.get("ref"),
                "mpn": c.get("mpn") or c.get("value"),
                "value": c.get("value") or c.get("mpn"),
                "package": c.get("package") or "",
                "footprint": c.get("footprint_id") or "",
            }
            for c in comps
        ]
    )
    req_desc = str(ann.get("prompt_text") or ann.get("prompt_short") or ann.get("description") or f"Design a {spec.get('domain', 'electronic')} circuit '{pname}'").strip()
    if "operating on power rails" in req_desc:
        user_content = (
            f"Requirements: {req_desc}\n"
            f"CircuitSpec: {json.dumps(spec)}\n"
            f"Verified Components: {comp_json}"
        )
    else:
        user_content = (
            f"Requirements: {req_desc} operating on power rails [{rail_names}] using verified components: "
            f"{comp_brief}. Preserve exact component values and connect {len(nets)} nets across {len(conns)} pin-to-pin links.\n"
            f"CircuitSpec: {json.dumps(spec)}\n"
            f"Verified Components: {comp_json}"
        )

    lines: list[str] = [
        f'"""SKiDL circuit for {pname} ({pid})."""',
        "from skidl import Part, Net, generate_netlist",
        "",
        "def build_circuit():",
    ]
    net_vars: dict[str, str] = {}
    for n in nets:
        nname = str(n.get("net_name"))
        nvar = _safe_var("net", nname)
        net_vars[nname] = nvar
        lines.append(f'    {nvar} = Net("{nname}")')
    lines.append("")

    comp_vars: dict[str, str] = {}
    for c in comps:
        ref = str(c.get("ref"))
        cvar = _safe_var("part", ref)
        comp_vars[ref] = cvar
        lib_id = str(c.get("kicad_lib_id") or "Device:R")
        lib, sym = lib_id.split(":", 1) if ":" in lib_id else ("Device", lib_id)
        val = str(c.get("value") or c.get("mpn") or sym)
        fp = str(c.get("footprint_id") or "")
        lines.append(f'    {cvar} = Part("{lib}", "{sym}", ref="{ref}", value="{val}", footprint="{fp}")')
    lines.append("")

    for conn in conns:
        nname = str(conn.get("net_name"))
        nvar = net_vars.get(nname) or _safe_var("net", nname)
        r1, p1 = comp_vars.get(str(conn.get("from_ref"))), str(conn.get("from_pin"))
        r2, p2 = comp_vars.get(str(conn.get("to_ref"))), str(conn.get("to_pin"))
        if r1 and r2:
            lines.append(f'    {nvar} += {r1}["{p1}"], {r2}["{p2}"]')

    lines.extend(["", 'if __name__ == "__main__":', "    build_circuit()", "    generate_netlist()", ""])
    return [
        {"role": "system", "content": SYSTEM_CIRCUIT_GEN},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": "\n".join(lines)},
    ]


def tokenize_messages_exact(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_length: int,
) -> dict[str, Any]:
    """Tokenize chat messages without silent truncation and enforce strict assistant-only loss masking."""
    if not messages or len(messages) < 2:
        return {"accepted": False, "reason": "invalid_messages", "token_count": 0}
    target = str(messages[-1].get("content") or "")
    if not target.strip():
        return {"accepted": False, "reason": "empty_assistant_target", "token_count": 0}

    has_tpl = bool(getattr(tokenizer, "chat_template", None))
    if has_tpl:
        prompt_str = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompt_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
        full_ids = list(tokenizer.encode(full_str, add_special_tokens=False))
    else:
        prompt_parts = [f"{m['role'].capitalize()}:\n{m['content']}" for m in messages[:-1]]
        prompt_str = "\n\n".join(prompt_parts) + "\n\nAssistant:\n"
        full_str = prompt_str + target + (tokenizer.eos_token or "")
        prompt_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
        full_ids = list(tokenizer.encode(full_str, add_special_tokens=False))

    total_len = len(full_ids)
    if total_len > max_seq_length:
        return {"accepted": False, "reason": f"oversized_sample:{total_len}>{max_seq_length}", "token_count": total_len}

    if len(prompt_ids) >= total_len:
        return {"accepted": False, "reason": "prompt_exceeds_or_matches_full_length", "token_count": total_len}

    # Verify strict prefix alignment so prompt/system tokens never bleed into unmasked loss
    if full_ids[: len(prompt_ids)] != prompt_ids:
        return {"accepted": False, "reason": "chat_template_prefix_mismatch", "token_count": total_len}

    labels = ([-100] * len(prompt_ids)) + full_ids[len(prompt_ids) :]
    unmasked = sum(1 for x in labels if x != -100)
    if unmasked <= 0:
        return {"accepted": False, "reason": "zero_unmasked_assistant_tokens", "token_count": total_len}

    return {
        "accepted": True,
        "token_count": total_len,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": unmasked,
        "input_ids": full_ids,
        "attention_mask": [1] * total_len,
        "labels": labels,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return compute_sha256(path)


class Phase21CurriculumBuilder:
    """Builds Stage 1 (Foundation), Stage 2 (Hierarchical Board), Stage 3 (Long Context), and Held-Out Task G."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.loader = DataEngineLoader(config.get_data_engine_root())

    def build_all(
        self,
        tokenizer: Any,
        model_id: str,
        model_revision: str,
        short_max_len: int = 1536,
        opt_max_len: int = 2048,
        long_max_len: int = 4096,
        stage2_foundation_replay_ratio: float = 0.15,
        max_oversample_factor: int = 4,
        seed: int = 42,
    ) -> dict[str, Any]:
        phase_dir = self.config.root_dir / "data" / "phase21"
        phase_dir.mkdir(parents=True, exist_ok=True)

        # 1. Run mandatory P21.1 audit first
        audit = Phase21DatasetAuditor(self.config).audit(tokenizer=tokenizer)

        eval_rows = self.loader.load_jsonl("evaluation_collection")
        sealed_boards = self.loader.load_sealed_board_benchmark()
        sealed_ids = {str(r.get("project_id")) for r in eval_rows if r.get("project_id")} | {
            str(b.get("board_id")) for b in sealed_boards if b.get("board_id")
        }

        sch_manifest = self.loader.load_manifest("schematic_and_circuit")
        ext_manifest = self.loader.load_external_skidl_manifest()
        lic_status_map: dict[str, str] = {}
        for m in (sch_manifest, ext_manifest):
            for entry in m.get("source_licence_summary", []):
                if entry.get("source_id") and entry.get("licensing_status"):
                    lic_status_map[str(entry["source_id"])] = str(entry["licensing_status"])

        annotations = {
            str(a.get("project_id")): a
            for a in self.loader.load_jsonl("natural_language_annotations")
            if a.get("project_id")
        }

        # --- STAGE 1: Foundation Circuit Mastery ---
        s1_dir = phase_dir / "stage1_foundation"
        s1_dir.mkdir(parents=True, exist_ok=True)
        seen_hashes: set[str] = set()
        seen_pids: set[str] = set()

        s1_raw_splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
        s1_tok_1536: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
        s1_2048: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
        s1_overlength: list[dict[str, Any]] = []

        # Collect V1 golden wired CircuitIR records
        for row in self.loader.load_jsonl("schematic_and_circuit"):
            pid = str(row.get("project_id") or "")
            split = str(row.get("partition_split") or "train")
            src = str(row.get("source_id") or "local_golden_kicad")
            cir = row.get("circuit_ir") or {}
            if split == "evaluation" or pid in sealed_ids or not cir.get("connections"):
                continue
            vals = row.get("validation_statuses") or {}
            if vals.get("components_verified") != "PASS" or vals.get("connectivity_verified") != "PASS":
                continue
            if not _is_permitted_licence(src, str(cir.get("source_licence") or ""), lic_status_map):
                continue
            ann = annotations.get(pid)
            if not ann or not str(ann.get("prompt_text") or ann.get("prompt_short") or ann.get("description") or "").strip():
                continue
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            msgs = circuit_ir_to_canonical_messages(row, ann)
            sample = {
                "sample_id": f"s1_{pid}",
                "project_id": pid,
                "family_id": str(row.get("family_id") or cir.get("family_id") or pid),
                "source_id": src,
                "quality_tier": "golden_circuit_ir",
                "partition": split,
                "priority_weight": 3,
                "messages": msgs,
            }
            if split in s1_raw_splits:
                s1_raw_splits[split].append(sample)

        # Collect V2 wired external SKiDL records
        for row in self.loader.load_external_skidl_generation():
            pid = str(row.get("project_id") or row.get("sample_id") or "")
            split = str(row.get("partition_split") or "train")
            src = str(row.get("source_id") or "abijah_netlist_sft")
            lic = str(row.get("source_license") or "")
            if split == "evaluation" or pid in sealed_ids:
                continue
            if row.get("sandbox_status") != "PASS" or row.get("provenance_status") != "VERIFIED":
                continue
            if not _is_permitted_licence(src, lic, lic_status_map):
                continue
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            ok_wire, _ = _has_wired_skidl(str(msgs[-1]["content"]))
            if not ok_wire:
                continue
            nhash = str(row.get("netlist_hash") or row.get("graph_fingerprint") or pid)
            if nhash in seen_hashes or pid in seen_pids:
                continue
            seen_hashes.add(nhash)
            seen_pids.add(pid)
            qcls = str(row.get("quality_class") or "B")
            sample = {
                "sample_id": str(row.get("sample_id") or pid),
                "project_id": pid,
                "family_id": str(row.get("family_id") or pid),
                "source_id": src,
                "quality_tier": f"Class_{qcls}",
                "partition": split,
                "priority_weight": 2 if qcls == "A" else 1,
                "messages": msgs,
            }
            if split in s1_raw_splits:
                s1_raw_splits[split].append(sample)

        # Tokenize Stage 1 train & validation cleanly without silent truncation
        s1_raw_1536: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
        s1_lengths_all: list[int] = []
        for split_name in ("train", "validation"):
            for sample in s1_raw_splits[split_name]:
                tok_opt = tokenize_messages_exact(sample["messages"], tokenizer, opt_max_len)
                if tok_opt["token_count"] > 0:
                    s1_lengths_all.append(tok_opt["token_count"])
                if not tok_opt["accepted"]:
                    s1_overlength.append({
                        "sample_id": sample["sample_id"],
                        "partition": split_name,
                        "token_count": tok_opt["token_count"],
                        "reason": tok_opt["reason"],
                    })
                    continue
                row_2048 = {
                    **sample,
                    "token_count": tok_opt["token_count"],
                    "prompt_tokens": tok_opt["prompt_tokens"],
                    "completion_tokens": tok_opt["completion_tokens"],
                    "input_ids": tok_opt["input_ids"],
                    "attention_mask": tok_opt["attention_mask"],
                    "labels": tok_opt["labels"],
                }
                s1_2048[split_name].append(row_2048)
                if tok_opt["token_count"] <= short_max_len:
                    s1_raw_1536[split_name].append({**sample, "token_count": tok_opt["token_count"]})
                    s1_tok_1536[split_name].append(row_2048)

        s1_hashes = {
            "train.jsonl": _write_jsonl(s1_dir / "train.jsonl", s1_raw_1536["train"]),
            "validation.jsonl": _write_jsonl(s1_dir / "validation.jsonl", s1_raw_1536["validation"]),
            "test.jsonl": _write_jsonl(s1_dir / "test.jsonl", s1_raw_splits["test"]),
            "train_tokenized.jsonl": _write_jsonl(s1_dir / "train_tokenized.jsonl", s1_tok_1536["train"]),
            "validation_tokenized.jsonl": _write_jsonl(s1_dir / "validation_tokenized.jsonl", s1_tok_1536["validation"]),
            "train_2048_tokenized.jsonl": _write_jsonl(s1_dir / "train_2048_tokenized.jsonl", s1_2048["train"]),
            "overlength.jsonl": _write_jsonl(s1_dir / "overlength.jsonl", s1_overlength),
        }
        s1_manifest = {
            "stage": "stage1_foundation",
            "short_max_seq_length": short_max_len,
            "optional_max_seq_length": opt_max_len,
            "total_wired_eligible": sum(len(v) for v in s1_raw_splits.values()),
            "counts_1536": {"train": len(s1_tok_1536["train"]), "validation": len(s1_tok_1536["validation"]), "test_isolated": len(s1_raw_splits["test"])},
            "counts_2048": {"train": len(s1_2048["train"]), "validation": len(s1_2048["validation"])},
            "overlength_gt_2048": len(s1_overlength),
            "token_stats": _token_stats(s1_lengths_all),
            "sha256": s1_hashes,
        }
        (s1_dir / "manifest.json").write_text(json.dumps(s1_manifest, indent=2), encoding="utf-8")

        # --- STAGE 2: Hierarchical Board Architecture (Tasks A, B, C, E, F) ---
        s2_dir = phase_dir / "stage2_hierarchical"
        s2_manifest_tasks: dict[str, Any] = {}
        s2_train_by_task: dict[str, list[dict[str, Any]]] = {}
        s2_val_all: list[dict[str, Any]] = []

        for short_name, full_tid in STAGE2_TASK_MAP.items():
            t_out = s2_dir / short_name
            t_out.mkdir(parents=True, exist_ok=True)
            recs = self.loader.load_v3_task_records(full_tid)
            raw_sp: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
            tok_sp: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
            t_over: list[dict[str, Any]] = []
            t_lens: list[int] = []

            for r in recs:
                bid = str(r.get("board_id") or "")
                if bid in sealed_ids:
                    continue
                part = str(r.get("partition") or "train")
                if part not in raw_sp:
                    part = "train"
                msgs = r.get("messages") or []
                res = tokenize_messages_exact(msgs, tokenizer, short_max_len)
                if res["token_count"] > 0:
                    t_lens.append(res["token_count"])
                if not res["accepted"]:
                    t_over.append({
                        "board_id": bid,
                        "task_id": full_tid,
                        "partition": part,
                        "token_count": res["token_count"],
                        "reason": res["reason"],
                    })
                    continue
                raw_rec = {
                    "sample_id": f"{short_name}_{bid}",
                    "board_id": bid,
                    "family_id": str(r.get("family_id") or bid),
                    "task_id": full_tid,
                    "short_task": short_name,
                    "partition": part,
                    "source_id": str(r.get("source_id") or "abae_v3"),
                    "source_licence": str(r.get("source_licence") or "MIT"),
                    "token_count": res["token_count"],
                    "messages": msgs,
                }
                tok_rec = {
                    **raw_rec,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "input_ids": res["input_ids"],
                    "attention_mask": res["attention_mask"],
                    "labels": res["labels"],
                }
                raw_sp[part].append(raw_rec)
                tok_sp[part].append(tok_rec)

            th = {
                "train.jsonl": _write_jsonl(t_out / "train.jsonl", raw_sp["train"]),
                "validation.jsonl": _write_jsonl(t_out / "validation.jsonl", raw_sp["validation"]),
                "train_tokenized.jsonl": _write_jsonl(t_out / "train_tokenized.jsonl", tok_sp["train"]),
                "validation_tokenized.jsonl": _write_jsonl(t_out / "validation_tokenized.jsonl", tok_sp["validation"]),
                "overlength.jsonl": _write_jsonl(t_out / "overlength.jsonl", t_over),
            }
            s2_train_by_task[full_tid] = tok_sp["train"]
            s2_val_all.extend(tok_sp["validation"])
            tm = {
                "task": short_name,
                "task_id": full_tid,
                "max_seq_length": short_max_len,
                "train_count": len(tok_sp["train"]),
                "validation_count": len(tok_sp["validation"]),
                "overlength_count": len(t_over),
                "token_stats": _token_stats(t_lens),
                "sha256": th,
            }
            (t_out / "manifest.json").write_text(json.dumps(tm, indent=2), encoding="utf-8")
            s2_manifest_tasks[short_name] = tm

        # Construct task-aware balanced Stage 2 training schedule + controlled foundation replay
        rng = random.Random(seed)
        active_counts = [len(v) for v in s2_train_by_task.values() if v]
        target_per_task = min(
            max(active_counts, default=0),
            max(1, min(active_counts, default=1) * max_oversample_factor),
        )
        balanced_s2: list[dict[str, Any]] = []
        sampling_freq: dict[str, int] = {}
        for tid, pool in s2_train_by_task.items():
            if not pool:
                sampling_freq[tid] = 0
                continue
            shuffled = list(pool)
            rng.shuffle(shuffled)
            chosen: list[dict[str, Any]] = []
            while len(chosen) < target_per_task:
                chosen.extend(shuffled[: max(0, target_per_task - len(chosen))])
                rng.shuffle(shuffled)
            sampling_freq[tid] = len(chosen)
            balanced_s2.extend(chosen)

        # Mix controlled foundation replay strictly from golden/Class_A wired Stage 1 train rows
        replay_pool = [r for r in s1_tok_1536["train"] if r.get("quality_tier") in {"golden_circuit_ir", "Class_A"}]
        if len(replay_pool) < 50:
            replay_pool = list(s1_tok_1536["train"])
        rng.shuffle(replay_pool)
        n_replay = int(round((stage2_foundation_replay_ratio / max(0.05, 1.0 - stage2_foundation_replay_ratio)) * len(balanced_s2)))
        replay_rows = replay_pool[: min(n_replay, len(replay_pool))]
        sampling_freq["stage1_foundation_replay"] = len(replay_rows)
        balanced_s2.extend(replay_rows)
        rng.shuffle(balanced_s2)

        s2_bal_hash = _write_jsonl(s2_dir / "balanced_train_tokenized.jsonl", balanced_s2)
        s2_val_hash = _write_jsonl(s2_dir / "combined_validation_tokenized.jsonl", s2_val_all)
        s2_manifest = {
            "stage": "stage2_hierarchical",
            "max_seq_length": short_max_len,
            "foundation_replay_ratio": stage2_foundation_replay_ratio,
            "max_oversample_factor": max_oversample_factor,
            "task_sampling_counts": sampling_freq,
            "total_balanced_train_examples": len(balanced_s2),
            "total_validation_examples": len(s2_val_all),
            "balanced_train_sha256": s2_bal_hash,
            "validation_sha256": s2_val_hash,
            "tasks": s2_manifest_tasks,
        }
        (s2_dir / "manifest.json").write_text(json.dumps(s2_manifest, indent=2), encoding="utf-8")

        # --- STAGE 3: Long-Context Board Synthesis (Task D, <=4096) ---
        s3_dir = phase_dir / "stage3_long_context"
        s3_task_dir = s3_dir / "task_d"
        s3_task_dir.mkdir(parents=True, exist_ok=True)
        d_recs = self.loader.load_v3_task_records(STAGE3_TASK_MAP["task_d"])
        d_raw: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
        d_tok: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
        d_over: list[dict[str, Any]] = []
        d_lens: list[int] = []
        for r in d_recs:
            bid = str(r.get("board_id") or "")
            if bid in sealed_ids:
                continue
            part = str(r.get("partition") or "train")
            if part not in d_raw:
                part = "train"
            msgs = r.get("messages") or []
            res = tokenize_messages_exact(msgs, tokenizer, long_max_len)
            if res["token_count"] > 0:
                d_lens.append(res["token_count"])
            if not res["accepted"]:
                d_over.append({"board_id": bid, "token_count": res["token_count"], "reason": res["reason"]})
                continue
            raw_r = {"sample_id": f"task_d_{bid}", "board_id": bid, "family_id": str(r.get("family_id") or bid), "task_id": "task_d_circuit_ir_skidl", "partition": part, "token_count": res["token_count"], "messages": msgs}
            tok_r = {**raw_r, "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"], "input_ids": res["input_ids"], "attention_mask": res["attention_mask"], "labels": res["labels"]}
            d_raw[part].append(raw_r)
            d_tok[part].append(tok_r)

        s3_hashes = {
            "train.jsonl": _write_jsonl(s3_task_dir / "train.jsonl", d_raw["train"]),
            "validation.jsonl": _write_jsonl(s3_task_dir / "validation.jsonl", d_raw["validation"]),
            "train_tokenized.jsonl": _write_jsonl(s3_task_dir / "train_tokenized.jsonl", d_tok["train"]),
            "validation_tokenized.jsonl": _write_jsonl(s3_task_dir / "validation_tokenized.jsonl", d_tok["validation"]),
            "overlength.jsonl": _write_jsonl(s3_task_dir / "overlength.jsonl", d_over),
        }
        s3_manifest = {
            "stage": "stage3_long_context",
            "task": "task_d",
            "max_seq_length": long_max_len,
            "train_count": len(d_tok["train"]),
            "validation_count": len(d_tok["validation"]),
            "overlength_count": len(d_over),
            "token_stats": _token_stats(d_lens),
            "sha256": s3_hashes,
        }
        (s3_dir / "manifest.json").write_text(json.dumps(s3_manifest, indent=2), encoding="utf-8")

        # --- HELD OUT: Task G (Phase 24 deferred) ---
        ho_dir = phase_dir / "held_out" / "task_g"
        ho_dir.mkdir(parents=True, exist_ok=True)
        g_recs = self.loader.load_v3_task_records(HELD_OUT_TASK_MAP["task_g"])
        g_hash = _write_jsonl(ho_dir / "task_g_held_out.jsonl", g_recs)
        (ho_dir / "manifest.json").write_text(
            json.dumps({
                "task_id": "task_g_design_review_repair",
                "status": "HELD_OUT_PHASE_24",
                "excluded_from_phase21_sft": True,
                "record_count": len(g_recs),
                "sha256": g_hash,
            }, indent=2),
            encoding="utf-8",
        )

        # Master curriculum manifest
        tok_vocab_fp = hashlib.sha256(json.dumps(sorted(tokenizer.get_vocab().items())[:500]).encode("utf-8")).hexdigest()[:16]
        curriculum_manifest = {
            "phase": "21",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_id": model_id,
            "hf_revision": model_revision,
            "tokenizer_fingerprint": tok_vocab_fp,
            "tokenizer_vocab_size": len(tokenizer),
            "audit_gate_passed": audit["overall_gate_passed"],
            "sealed_eval_exclusion_count": len(sealed_ids),
            "no_silent_truncation_enforced": True,
            "general_mix_enabled": False,
            "stage1_foundation": s1_manifest,
            "stage2_hierarchical": s2_manifest,
            "stage3_long_context": s3_manifest,
            "held_out_task_g_count": len(g_recs),
        }
        (phase_dir / "curriculum_manifest.json").write_text(json.dumps(curriculum_manifest, indent=2), encoding="utf-8")
        return curriculum_manifest
