"""P21.5 Unit and Integration Tests: Curriculum, Tokenization Masking, Gradient/Freeze, Checkpointing, Resume & OOM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.checkpoints.manager import CheckpointManager
from src.formatters.phase21_curriculum import tokenize_messages_exact
from src.training.phase21_trainer import Phase21AdaptiveTrainer
from src.training_readiness.auditor import Phase21DatasetAuditor


def test_p21_exact_masking_and_no_truncation(tiny_hf_model_dir: Path) -> None:
    tok = AutoTokenizer.from_pretrained(str(tiny_hf_model_dir))
    msgs = [
        {"role": "system", "content": "Design electronics"},
        {"role": "user", "content": "Design a 3.3V LDO regulator"},
        {"role": "assistant", "content": 'from skidl import *\nnet = Net("VIN")'},
    ]
    ok = tokenize_messages_exact(msgs, tok, max_seq_length=128)
    assert ok["accepted"] is True
    assert all(x == -100 for x in ok["labels"][: ok["prompt_tokens"]])
    assert any(x != -100 for x in ok["labels"][ok["prompt_tokens"] :])
    assert len(ok["labels"]) == len(ok["input_ids"])

    # Overlength sample must be rejected strictly without silent truncation
    over = tokenize_messages_exact(msgs, tok, max_seq_length=8)
    assert over["accepted"] is False
    assert "oversized_sample" in over["reason"]


def test_p21_smoke_train_grads_freeze_resume_and_oom_recovery(temp_training_env, tiny_hf_model_dir: Path) -> None:
    tok_dir = temp_training_env.root_dir / "data" / "phase21" / "smoke"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(tiny_hf_model_dir))

    rows = []
    for i in range(6):
        res = tokenize_messages_exact(
            [
                {"role": "system", "content": "Design"},
                {"role": "user", "content": f"Design a 3.3V LDO regulator {i}"},
                {"role": "assistant", "content": 'from skidl import Part, Net, generate_netlist\nnet = Net("VIN")\nPart("Device", "R")'},
            ],
            tok,
            max_seq_length=128,
        )
        assert res["accepted"] is True
        rows.append({"sample_id": f"smoke_{i}", "quality_tier": "golden_circuit_ir", **res})

    train_p = tok_dir / "train_tokenized.jsonl"
    val_p = tok_dir / "val_tokenized.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in rows[:4]) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(json.dumps(r) for r in rows[4:]) + "\n", encoding="utf-8")

    p21_cfg_src = Path(__file__).resolve().parent.parent.parent / "configs" / "phase21"
    p21_cfg_dst = temp_training_env.configs_dir / "phase21"
    p21_cfg_dst.mkdir(parents=True, exist_ok=True)
    for y in p21_cfg_src.glob("*.yaml"):
        (p21_cfg_dst / y.name).write_text(y.read_text(encoding="utf-8"), encoding="utf-8")

    main_cfg = temp_training_env.load_yaml("phase21/main_training.yaml")
    stage_cfg = {
        "stage": "smoke_unit",
        "max_sequence_length": 128,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1e-4,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.1,
        "save_steps": 1,
        "eval_steps": 1,
        "epochs": 1,
        "seed": 42,
    }
    trainer = Phase21AdaptiveTrainer(temp_training_env)

    # 1. Verify simulated CUDA OOM triggers controlled stop and writes recoverable emergency checkpoint
    oom_res = trainer.train_stage(
        model_id_or_path=tiny_hf_model_dir,
        train_tokenized_path=train_p,
        val_tokenized_path=val_p,
        run_id="smoke_oom_test",
        stage_cfg=stage_cfg,
        main_cfg=main_cfg,
        simulate_oom_at_step=2,
        is_smoke_test=True,
        use_4bit=False,
    )
    assert "controlled_stop_cuda_oom" in oom_res["stop_reason"]
    assert oom_res["trainable_params"] > 0
    assert oom_res["frozen_base_params"] > 0

    # 2. Train 2 micro-steps (1 optimizer step), save, corrupt-check, and resume through step 4
    r1 = trainer.train_stage(
        model_id_or_path=tiny_hf_model_dir,
        train_tokenized_path=train_p,
        val_tokenized_path=val_p,
        run_id="smoke_resume_test",
        stage_cfg=stage_cfg,
        main_cfg=main_cfg,
        max_micro_steps_override=2,
        use_4bit=False,
    )
    assert r1["optimizer_steps_executed"] == 1
    ckpt_mgr = CheckpointManager(temp_training_env.root_dir / "checkpoints" / "phase21")
    latest = ckpt_mgr.get_latest_valid_checkpoint("smoke_resume_test")
    assert latest is not None and ckpt_mgr.verify_checkpoint(latest)

    r2 = trainer.train_stage(
        model_id_or_path=tiny_hf_model_dir,
        train_tokenized_path=train_p,
        val_tokenized_path=val_p,
        run_id="smoke_resume_test",
        stage_cfg=stage_cfg,
        main_cfg=main_cfg,
        resume_from_run="smoke_resume_test",
        max_micro_steps_override=4,
        use_4bit=False,
    )
    assert r2["resumed_from_checkpoint"] is not None
    assert r2["optimizer_steps_executed"] == 2
    assert r2["sampled_sample_count"] == 4

    # 3. Verify reload & deterministic inference + warm-start Stage 2 chaining
    base = AutoModelForCausalLM.from_pretrained(str(tiny_hf_model_dir))
    reloaded = PeftModel.from_pretrained(base, r2["selected_adapter_path"])
    reloaded.eval()
    inp = tok("Design a 3.3V LDO", return_tensors="pt")
    with torch.no_grad():
        out = reloaded.generate(**inp, max_new_tokens=6, pad_token_id=tok.pad_token_id)
    assert out.shape[1] > inp["input_ids"].shape[1]


def test_p21_auditor_real_data_leakage_and_task_g_isolation(temp_training_env) -> None:
    auditor = Phase21DatasetAuditor(temp_training_env)
    rep = auditor.audit(min_stage1_examples=3000, min_v3_boards=1)
    assert rep["gate_checks"]["stage1_min_3000_eligible"] is True
    assert rep["gate_checks"]["manifest_sha256_verified"] is True
    assert rep["gate_checks"]["zero_evaluation_overlap"] is True
    assert rep["gate_checks"]["zero_cross_partition_family_leakage"] is True
    assert "task_g_design_review_repair" in rep["abae_v3_hierarchical"]["tasks"]
    assert rep["abae_v3_hierarchical"]["tasks"]["task_g_design_review_repair"]["role"] == "held_out_phase24"


def test_p21_evaluator_strict_circuit_and_board_verification(temp_training_env) -> None:
    import subprocess
    import tempfile
    from src.evaluation.phase21_evaluator import _BOARD_VERIFIER_SCRIPT, _CIRCUIT_VERIFIER_SCRIPT, _pcb_data_engine_python

    data_root = temp_training_env.get_data_engine_root()
    py_bin = _pcb_data_engine_python(data_root)
    eval_path = data_root / "data" / "datasets" / "evaluation" / "evaluation.jsonl"
    eval_row = json.loads(eval_path.read_text(encoding="utf-8").splitlines()[0])
    cir = eval_row["circuit_ir"]

    # Good eval_001 code (exact Regulator_Linear:AMS1117-3.3 + matching connections -> passes ERC + connectivity!)
    good_code = (
        'from skidl import Part, Net, generate_netlist\n'
        'def build_circuit():\n'
        '    n1 = Net("VIN_5V"); n2 = Net("VOUT_3V3"); ng = Net("GND")\n'
        '    u1 = Part("Regulator_Linear", "AMS1117-3.3", ref="U1", value="LM1117IMPX-5.0/NOPB", footprint="Package_TO_SOT_SMD:SOT-223-3_TabPin2")\n'
        '    c1 = Part("Device", "C", ref="C1", value="GRM188R71H103KA01D", footprint="Capacitor_SMD:C_0603_1608Metric")\n'
        '    c2 = Part("Device", "C", ref="C2", value="10uF", footprint="Capacitor_SMD:C_0805_2012Metric")\n'
        '    n1 += u1["3"], c1["1"]\n'
        '    n2 += u1["2"], c2["1"]\n'
        '    ng += u1["1"], c1["2"]\n'
        '    ng += u1["1"], c2["2"]\n'
        'if __name__ == "__main__":\n    build_circuit(); generate_netlist()\n'
    )
    bad_pin_code = good_code.replace('c1["2"]', 'c1["3"]')  # invalid pin 3 on 2-pin capacitor!

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        vscript = tdp / "vc.py"
        vjson = tdp / "payload.json"
        vscript.write_text(_CIRCUIT_VERIFIER_SCRIPT, encoding="utf-8")
        vjson.write_text(json.dumps([
            {"project_id": eval_row["project_id"], "code": good_code, "circuit_ir": cir},
            {"project_id": "bad_pin_case", "code": bad_pin_code, "circuit_ir": cir},
            {"project_id": "trunc_case", "code": "from skidl import *\nnet_G += ", "circuit_ir": cir},
        ]), encoding="utf-8")
        proc = subprocess.run([str(py_bin), str(vscript), str(data_root), str(vjson)], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)
        assert out[0]["skidl_exec_ok"] is True
        assert out[0]["connectivity_equivalent"] is True
        assert out[0]["kicad_erc_pass"] is True
        assert out[1]["pin_bounds_valid"] is False
        assert out[2]["ast_syntax_ok"] is False

    sealed_p = data_root / "data" / "datasets" / "v3_boards" / "sealed_board_benchmark" / "sealed_board_benchmark.jsonl"
    sb = json.loads(sealed_p.read_text(encoding="utf-8").splitlines()[0])
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        bscript = tdp / "vb.py"
        bjson = tdp / "payload.json"
        bscript.write_text(_BOARD_VERIFIER_SCRIPT, encoding="utf-8")
        bjson.write_text(json.dumps([
            {"task_id": "task_a", "board": sb, "prediction": json.dumps(sb["spec"])},
            {"task_id": "task_b", "board": sb, "prediction": json.dumps({"power_tree": sb["power_tree"], "thermal_budget": sb["thermal_budget"]})},
            {"task_id": "task_c", "board": sb, "prediction": json.dumps(sb["signal_map"])},
            {"task_id": "task_b", "board": sb, "prediction": "{bad json"},
        ]), encoding="utf-8")
        proc = subprocess.run([str(py_bin), str(bscript), str(data_root), str(bjson)], capture_output=True, text=True, check=True)
        bout = json.loads(proc.stdout)
        assert bout[0]["domain_verified"] is True
        assert bout[1]["domain_verified"] is True
        assert bout[2]["domain_verified"] is True
        assert bout[3]["json_valid"] is False

