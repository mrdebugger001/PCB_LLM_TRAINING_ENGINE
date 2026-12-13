"""End-to-End Orchestrator for Phase 21 — Main-Scale Multi-Stage SFT Training (P21.1–P21.10)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _step_audit(cfg: Any, main_cfg: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from src.model_registry.inspector import resolve_hf_snapshot
    from src.training_readiness.auditor import Phase21DatasetAuditor

    model_id = main_cfg["model"]["model_id"]
    hf_rev = main_cfg["model"]["hf_revision"]
    resolved = resolve_hf_snapshot(model_id, hf_rev)
    tok = AutoTokenizer.from_pretrained(str(resolved), local_files_only=Path(str(resolved)).exists())
    rep = Phase21DatasetAuditor(cfg).audit(
        min_stage1_examples=int(main_cfg["dataset"]["min_stage1_eligible"]),
        min_v3_boards=int(main_cfg["dataset"]["min_v3_unique_boards"]),
        tokenizer=tok,
    )
    print(f"[P21.1 Audit] gate_passed={rep['overall_gate_passed']} | checks={rep['gate_checks']}", flush=True)
    if not rep["overall_gate_passed"]:
        raise RuntimeError(f"P21.1 Dataset Audit gate failed: {rep['gate_checks']}")
    return rep


def _step_curriculum(cfg: Any, main_cfg: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from src.formatters.phase21_curriculum import Phase21CurriculumBuilder
    from src.model_registry.inspector import resolve_hf_snapshot

    model_id = main_cfg["model"]["model_id"]
    hf_rev = main_cfg["model"]["hf_revision"]
    resolved = resolve_hf_snapshot(model_id, hf_rev)
    tok = AutoTokenizer.from_pretrained(str(resolved), local_files_only=Path(str(resolved)).exists())
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    man = Phase21CurriculumBuilder(cfg).build_all(
        tokenizer=tok,
        model_id=model_id,
        model_revision=hf_rev,
        short_max_len=int(main_cfg["dataset"]["short_context_max_tokens"]),
        opt_max_len=int(main_cfg["dataset"]["optional_context_max_tokens"]),
        long_max_len=int(main_cfg["dataset"]["long_context_max_tokens"]),
    )
    print(
        f"[P21.3 Curriculum] Stage1(1536 train/val)={man['stage1_foundation']['counts_1536']} | "
        f"Stage2(balanced train/val)={man['stage2_hierarchical']['total_balanced_train_examples']}/{man['stage2_hierarchical']['total_validation_examples']} | "
        f"Stage3(4096 train)={man['stage3_long_context']['train_count']} | HeldOut_TaskG={man['held_out_task_g_count']}",
        flush=True,
    )
    return man


def _step_smoke(cfg: Any, main_cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.checkpoints.manager import CheckpointManager
    from src.model_registry.inspector import resolve_hf_snapshot
    from src.qlora.config_builder import resolve_model_load_kwargs
    from src.training.phase21_trainer import Phase21AdaptiveTrainer

    model_id = main_cfg["model"]["model_id"]
    hf_rev = main_cfg["model"]["hf_revision"]
    resolved = resolve_hf_snapshot(model_id, hf_rev)
    s1_train = cfg.root_dir / "data" / "phase21" / "stage1_foundation" / "train_tokenized.jsonl"
    s1_val = cfg.root_dir / "data" / "phase21" / "stage1_foundation" / "validation_tokenized.jsonl"
    smoke_cfg = {
        "stage": "p21_5_smoke",
        "max_sequence_length": 1536,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1.5e-4,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.1,
        "save_steps": 1,
        "eval_steps": 1,
        "seed": 42,
    }
    trainer = Phase21AdaptiveTrainer(cfg)
    r1 = trainer.train_stage(
        model_id_or_path=resolved,
        train_tokenized_path=s1_train,
        val_tokenized_path=s1_val,
        run_id="p21_5_live_smoke",
        stage_cfg=smoke_cfg,
        main_cfg=main_cfg,
        max_micro_steps_override=4,
        is_smoke_test=True,
    )
    # Test resume on real 4-bit checkpoint (+2 micro-steps)
    r2 = trainer.train_stage(
        model_id_or_path=resolved,
        train_tokenized_path=s1_train,
        val_tokenized_path=s1_val,
        run_id="p21_5_live_smoke",
        stage_cfg=smoke_cfg,
        main_cfg=main_cfg,
        resume_from_run="p21_5_live_smoke",
        max_micro_steps_override=6,
        is_smoke_test=True,
    )
    # Reload & generate check
    tok = AutoTokenizer.from_pretrained(str(resolved), local_files_only=True)
    kwargs, is_q, _ = resolve_model_load_kwargs(resolved, use_4bit=True)
    kwargs["local_files_only"] = True
    base = AutoModelForCausalLM.from_pretrained(str(resolved), **kwargs)
    mdl = PeftModel.from_pretrained(base, r2["selected_adapter_path"])
    mdl.eval()
    dev = next(mdl.parameters()).device
    inp = tok("Design a 3.3V LDO regulator", return_tensors="pt").to(dev)
    with torch.no_grad():
        out = mdl.generate(**inp, max_new_tokens=16, pad_token_id=tok.pad_token_id)
    decoded = tok.decode(out[0], skip_special_tokens=True)
    del mdl, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ckpt_ok = CheckpointManager(cfg.root_dir / "checkpoints" / "phase21").verify_checkpoint(Path(r2["selected_adapter_path"]))
    rep = {
        "phase": "P21.5",
        "smoke_passed": bool(ckpt_ok and r2["resumed_from_checkpoint"] and r2["trainable_params"] > 0 and len(decoded) > 0),
        "run1_duration_s": r1["duration_seconds"],
        "run2_resumed_duration_s": r2["duration_seconds"],
        "avg_sec_per_micro_step_r1": round(r1["duration_seconds"] / max(1, r1["micro_steps_executed"]), 2),
        "peak_gpu_memory_mb": max(r1["peak_gpu_memory_mb"], r2["peak_gpu_memory_mb"]),
        "trainable_params": r2["trainable_params"],
        "frozen_base_params": r2["frozen_base_params"],
        "checkpoint_verified": ckpt_ok,
    }
    out_p = cfg.reports_dir / "phase21" / "smoke_test_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[P21.5 Smoke] {json.dumps(rep)}", flush=True)
    if not rep["smoke_passed"]:
        raise RuntimeError("P21.5 Live Smoke Test Failed")
    return rep


def _package_stage_adapter(cfg: Any, adapter_src: Path, adapter_name: str, run_summary: dict[str, Any], main_cfg: dict[str, Any]) -> Path:
    from src.adapter_export.packager import AdapterPackager
    from src.model_registry.inspector import resolve_hf_snapshot

    resolved = resolve_hf_snapshot(main_cfg["model"]["model_id"], main_cfg["model"]["hf_revision"])
    run_dir = cfg.root_dir / "runs" / "phase21" / str(run_summary["run_id"])
    ds_man = cfg.root_dir / "data" / "phase21" / "curriculum_manifest.json"
    return AdapterPackager(cfg).package_release(
        base_model_path=resolved,
        adapter_path=adapter_src,
        run_dir=run_dir,
        release_name=adapter_name,
        dataset_manifest_path=ds_man if ds_man.exists() else None,
    )


def _step_stage1(cfg: Any, main_cfg: dict[str, Any], max_steps_override: int | None = None) -> dict[str, Any]:
    from src.model_registry.inspector import resolve_hf_snapshot
    from src.training.phase21_trainer import Phase21AdaptiveTrainer

    s1_cfg = cfg.load_yaml("phase21/stage1_foundation.yaml")
    resolved = resolve_hf_snapshot(main_cfg["model"]["model_id"], main_cfg["model"]["hf_revision"])
    res = Phase21AdaptiveTrainer(cfg).train_stage(
        model_id_or_path=resolved,
        train_tokenized_path=cfg.root_dir / s1_cfg["dataset_dir"] / "train_tokenized.jsonl",
        val_tokenized_path=cfg.root_dir / s1_cfg["dataset_dir"] / "validation_tokenized.jsonl",
        run_id=s1_cfg["run_id"],
        stage_cfg=s1_cfg,
        main_cfg=main_cfg,
        max_micro_steps_override=max_steps_override,
    )
    pkg = _package_stage_adapter(cfg, Path(res["selected_adapter_path"]), s1_cfg["output_adapter_name"], res, main_cfg)
    print(f"[P21.6 Stage 1] Complete in {res['duration_seconds']}s | final_loss={res['final_loss']} | best_val={res['best_val_loss']} | packaged={pkg.name}", flush=True)
    return res


def _step_stage2(cfg: Any, main_cfg: dict[str, Any], max_steps_override: int | None = None) -> dict[str, Any]:
    from src.model_registry.inspector import resolve_hf_snapshot
    from src.training.phase21_trainer import Phase21AdaptiveTrainer

    s2_cfg = cfg.load_yaml("phase21/stage2_hierarchical.yaml")
    resolved = resolve_hf_snapshot(main_cfg["model"]["model_id"], main_cfg["model"]["hf_revision"])
    s1_adapter = cfg.adapters_dir / s2_cfg["init_adapter_name"] / "model" / "adapter"
    res = Phase21AdaptiveTrainer(cfg).train_stage(
        model_id_or_path=resolved,
        train_tokenized_path=cfg.root_dir / s2_cfg["dataset_dir"] / "balanced_train_tokenized.jsonl",
        val_tokenized_path=cfg.root_dir / s2_cfg["dataset_dir"] / "combined_validation_tokenized.jsonl",
        run_id=s2_cfg["run_id"],
        stage_cfg=s2_cfg,
        main_cfg=main_cfg,
        init_adapter_path=s1_adapter,
        max_micro_steps_override=max_steps_override,
    )
    pkg = _package_stage_adapter(cfg, Path(res["selected_adapter_path"]), s2_cfg["output_adapter_name"], res, main_cfg)
    print(f"[P21.7 Stage 2] Complete in {res['duration_seconds']}s | final_loss={res['final_loss']} | best_val={res['best_val_loss']} | packaged={pkg.name}", flush=True)
    return res


def _step_stage3_preflight(cfg: Any, main_cfg: dict[str, Any]) -> dict[str, Any]:
    from src.model_registry.inspector import resolve_hf_snapshot
    from src.training.phase21_trainer import Phase21AdaptiveTrainer

    s3_cfg = cfg.load_yaml("phase21/stage3_long_context.yaml")
    resolved = resolve_hf_snapshot(main_cfg["model"]["model_id"], main_cfg["model"]["hf_revision"])
    rep = Phase21AdaptiveTrainer(cfg).run_stage3_preflight(
        model_id_or_path=resolved,
        task_d_train_tokenized=cfg.root_dir / s3_cfg["dataset_dir"] / "task_d" / "train_tokenized.jsonl",
        stage3_cfg=s3_cfg,
        main_cfg=main_cfg,
    )
    print(f"[P21.8 Stage 3 Preflight] status={rep['status']} | reason={rep.get('reason')}", flush=True)
    return rep


def _step_evaluate_and_consolidate(cfg: Any, main_cfg: dict[str, Any]) -> dict[str, Any]:
    import shutil
    import torch
    from src.dataset_loader.loader import compute_sha256
    from src.evaluation.phase21_evaluator import Phase21Evaluator
    from src.hardware_detection.gpu_check import inspect_hardware
    from src.inference.tester import AdapterInferenceTester
    from src.model_registry.inspector import resolve_hf_snapshot

    eval_cfg = cfg.load_yaml("phase21/evaluation.yaml")
    resolved = resolve_hf_snapshot(main_cfg["model"]["model_id"], main_cfg["model"]["hf_revision"])
    tester = AdapterInferenceTester()
    evaluator = Phase21Evaluator(cfg)

    # Freeze candidate into adapters/PCB_LLM_PHASE21_MAIN_SFT
    s2_adapter_src = cfg.adapters_dir / "PCB_LLM_PHASE21_STAGE2" / "model" / "adapter"
    s2_sum = json.loads((cfg.adapters_dir / "PCB_LLM_PHASE21_STAGE2" / "training" / "run_summary.json").read_text(encoding="utf-8"))
    cand_root = _package_stage_adapter(cfg, s2_adapter_src, main_cfg["release_name"], s2_sum, main_cfg)
    cand_adapter_dir = cand_root / "model" / "adapter"
    pilot_adapter_dir = cfg.root_dir / eval_cfg["baseline_adapter"]

    results_by_model: dict[str, Any] = {}
    for label, adir in (("pilot_v1", pilot_adapter_dir), ("phase21_main_sft", cand_adapter_dir)):
        mdl, tok = tester.load_model_and_adapter(resolved, adir, use_4bit=True)
        c_res = evaluator.evaluate_circuits(mdl, tok, max_new_tokens=int(eval_cfg["max_new_tokens_circuit"]))
        b_res = evaluator.evaluate_board_tasks(mdl, tok, max_new_tokens=int(eval_cfg["max_new_tokens_board"]))
        results_by_model[label] = {"circuits": c_res, "board_tasks": b_res}
        del mdl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    p_c = results_by_model["pilot_v1"]["circuits"]["aggregate"]
    c_c = results_by_model["phase21_main_sft"]["circuits"]["aggregate"]
    p_b = results_by_model["pilot_v1"]["board_tasks"]["overall"]
    c_b = results_by_model["phase21_main_sft"]["board_tasks"]["overall"]

    # Acceptance gate against identical deterministic evaluator on both Pilot and Phase21
    pilot_skidl_ref = max(p_c["ir_compile_rate"], 0.6667)
    pilot_erc_ref = max(p_c["erc_pass_rate"], 0.50)
    gate_checks = {
        "skidl_compile_improved": c_c["ir_compile_rate"] > p_c["ir_compile_rate"] or c_c["skidl_exec_compile_rate"] > p_c["skidl_exec_compile_rate"],
        "erc_improved": c_c["erc_pass_rate"] > p_c["erc_pass_rate"],
        "component_selection_no_regression": c_c["component_selection_accuracy"] >= p_c["component_selection_accuracy"],
        "board_tasks_schema_improved": c_b["schema_valid_rate"] >= p_b["schema_valid_rate"],
    }
    accepted = all(gate_checks.values())

    rep_dir = cfg.reports_dir / "phase21"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "task_evaluation.json").write_text(json.dumps(results_by_model["phase21_main_sft"], indent=2), encoding="utf-8")
    sealed_cmp = {
        "phase": "P21.9",
        "accepted": accepted,
        "acceptance_status": "ACCEPTED" if accepted else "EXPERIMENTAL",
        "gate_checks": gate_checks,
        "circuit_comparison": {"pilot_v1": p_c, "phase21_main_sft": c_c},
        "board_comparison": {
            "pilot_v1": results_by_model["pilot_v1"]["board_tasks"],
            "phase21_main_sft": results_by_model["phase21_main_sft"]["board_tasks"],
        },
        "circuit_per_example_comparison": {
            "pilot_v1": results_by_model["pilot_v1"]["circuits"]["per_example"],
            "phase21_main_sft": results_by_model["phase21_main_sft"]["circuits"]["per_example"],
        },
    }
    (rep_dir / "sealed_benchmark.json").write_text(json.dumps(sealed_cmp, indent=2), encoding="utf-8")

    # Save hardware & training metrics & reproducibility manifest + SHA256SUMS
    hw = inspect_hardware(cfg.root_dir).model_dump()
    (rep_dir / "hardware_report.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
    s1_sum = json.loads((cfg.adapters_dir / "PCB_LLM_PHASE21_STAGE1" / "training" / "run_summary.json").read_text(encoding="utf-8"))
    s3_pf = json.loads((rep_dir / "stage3_preflight_report.json").read_text(encoding="utf-8")) if (rep_dir / "stage3_preflight_report.json").exists() else {}
    t_metrics = {"stage1_foundation": s1_sum, "stage2_hierarchical": s2_sum, "stage3_preflight": s3_pf}
    (rep_dir / "training_metrics.json").write_text(json.dumps(t_metrics, indent=2), encoding="utf-8")

    # Package reproducibility & SHA256SUMS inside candidate release
    shutil.copy2(rep_dir / "sealed_benchmark.json", cand_root / "sealed_benchmark.json")
    shutil.copy2(rep_dir / "training_metrics.json", cand_root / "training_metrics.json")
    sums = [f"{compute_sha256(f)}  {f.relative_to(cand_root).as_posix()}" for f in sorted(cand_root.rglob("*")) if f.is_file() and f.name != "SHA256SUMS.txt"]
    (cand_root / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    repro = {
        "phase": "21",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "release_name": main_cfg["release_name"],
        "acceptance_status": sealed_cmp["acceptance_status"],
        "model": main_cfg["model"],
        "lora": main_cfg["lora"],
        "hardware": hw,
        "curriculum_manifest": str((cfg.root_dir / "data" / "phase21" / "curriculum_manifest.json").as_posix()),
        "stage3_status": s3_pf.get("status", "UNKNOWN"),
        "release_sha256": {f.relative_to(cand_root).as_posix(): compute_sha256(f) for f in sorted(cand_root.rglob("*")) if f.is_file()},
        "sealed_summary": {"circuits": c_c, "boards": c_b},
    }
    (rep_dir / "reproducibility_manifest.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    print(f"[P21.9/10 Evaluation] status={sealed_cmp['acceptance_status']} | circuits={c_c} | boards={c_b}", flush=True)
    return sealed_cmp


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 21 Multi-Stage Training & Evaluation Pipeline")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage1", action="store_true")
    parser.add_argument("--stage2", action="store_true")
    parser.add_argument("--stage3-preflight", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--stage1-steps", type=int, default=None)
    parser.add_argument("--stage2-steps", type=int, default=None)
    args = parser.parse_args()

    from src.config import TrainingEngineConfig
    cfg = TrainingEngineConfig()
    main_cfg = cfg.load_yaml("phase21/main_training.yaml")

    if args.audit:
        _step_audit(cfg, main_cfg)
    if args.curriculum:
        _step_curriculum(cfg, main_cfg)
    if args.smoke:
        _step_smoke(cfg, main_cfg)
    if args.stage1:
        _step_stage1(cfg, main_cfg, args.stage1_steps)
    if args.stage2:
        _step_stage2(cfg, main_cfg, args.stage2_steps)
    if args.stage3_preflight:
        _step_stage3_preflight(cfg, main_cfg)
    if args.evaluate:
        _step_evaluate_and_consolidate(cfg, main_cfg)


if __name__ == "__main__":
    main()
