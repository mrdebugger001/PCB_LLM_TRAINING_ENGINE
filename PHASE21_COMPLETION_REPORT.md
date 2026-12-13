# Phase 21 Completion Report — Main-Scale Multi-Stage SFT (`PCB_LLM_PHASE21_MAIN_SFT`)

**Outcome:** **`EXPERIMENTAL`** (`accepted: false` — all infrastructure, P21.1–P21.9 gates, training runs, and sealed evaluations executed cleanly with real metrics; circuit accuracy did not beat `pilot_v1` while structured board JSON generation rose from `0% -> 40%` valid JSON / `80%` `task_b` schema validity).  
**Active Recommendation:** Preserve [`adapters/PCB_LLM_RELEASE_v1`](adapters/PCB_LLM_RELEASE_v1/) as the circuit-only baseline; treat [`adapters/PCB_LLM_PHASE21_MAIN_SFT`](adapters/PCB_LLM_PHASE21_MAIN_SFT/) as the experimental v2 multi-stage board+circuit checkpoint and iterate with joint multi-task replay + longer Stage 1/2 training + `2048`-token board generation budget.

---

## 1. Sub-Phase Execution Summary (`P21.0 – P21.10`)

| Sub-Phase | Status | Verified Artifact / Outcome |
|---|---|---|
| **P21.0 Baseline & Environment Snapshot** | **PASS** | Pinned `unsloth/DeepSeek-R1-0528-Qwen3-8B-bnb-4bit` (`6115346c3f9243e44d9fcf2737ff78ec59d535b2`), NF4 QLoRA verified (`qlora_forward_backward_ok: true`), pilot snapshot saved to [`reports/phase21/p21_0_baseline_snapshot.json`](reports/phase21/p21_0_baseline_snapshot.json) & [`pilot_baseline_snapshot.json`](reports/phase21/pilot_baseline_snapshot.json). |
| **P21.1 Main-Scale Dataset Audit** | **PASS** | `overall_gate_passed: true` — **`3,762`** verified wired circuits (gate `>=3,000`), `4,368` defective/unwired rejected honestly, **`10/10`** SHA-256 checks valid, **`0`** evaluation/sealed/cross-partition family leakage ([`reports/phase21/dataset_audit.json`](reports/phase21/dataset_audit.json)). |
| **P21.2 ABAE V3 Board Expansion** | **PASS** | Expanded [`PCB_DATA_ENGINE/src/board_synthetic/generator.py`](../PCB_DATA_ENGINE/src/board_synthetic/generator.py) to **`182` clean KiCad-10 verified unique boards** across `34` family groups (`146` train / `36` validation, `0` cross-family leakage), `5` sealed eval boards, `29/29` `PCB_DATA_ENGINE` tests passing. |
| **P21.3 Task-Aware Curriculum & Tokenization** | **PASS** | Built Stage 1 (`2,380` train / `324` val / `337` test @ `1,536` tok), Stage 2 balanced (`859` train / `171` val across Tasks A/B/C/E/F + `15%` replay), Stage 3 (`136/29` @ `4,096` tok), Task G quarantined (`4` rows in `data/phase21/held_out/task_g/`). Zero silent truncation; exact `-100` assistant masking ([`data/phase21/curriculum_manifest.json`](data/phase21/curriculum_manifest.json)). |
| **P21.4 RTX 4060 Memory Optimization** | **PASS** | Eliminated `prepare_model_for_kbit_training` fp32 bloat (`+2.49 GB`) on `bf16` CUDA via native `bf16` + `enable_input_require_grads()` + `128`-token chunked cross-entropy in [`src/training/phase21_trainer.py`](src/training/phase21_trainer.py), keeping peak GPU memory at `7.55–7.73 GB` inside the 8 GB RTX 4060. |
| **P21.5 Live GPU Smoke & Recovery** | **PASS** | `smoke_passed: true`, `checkpoint_verified: true`, resume & CUDA OOM recovery gates verified ([`reports/phase21/smoke_test_report.json`](reports/phase21/smoke_test_report.json)). |
| **P21.6 Stage 1 Foundation QLoRA** | **PASS** | `480` micro-steps (`60` opt steps, `2,288.68 s`), peak VRAM `7,730.71 MB`, best val loss `0.322837`, packaged as [`adapters/PCB_LLM_PHASE21_STAGE1`](adapters/PCB_LLM_PHASE21_STAGE1/). |
| **P21.7 Stage 2 Hierarchical Board QLoRA** | **PASS** | Warm-started from Stage 1; `320` micro-steps (`40` opt steps, `1,607.18 s`), peak VRAM `7,606.06 MB`, best val loss `0.418164`, packaged as [`adapters/PCB_LLM_PHASE21_STAGE2`](adapters/PCB_LLM_PHASE21_STAGE2/). |
| **P21.8 Stage 3 Long-Context (`task_d`)** | **DEFERRED** | **`DEFERRED_HARDWARE_LIMIT`**: standard QLoRA hit `14.23 GiB` CUDA OOM; even with `bf16` + chunked CE loss, `4,041`-token backward exceeded `8.0 GB` VRAM (`11.43 + 1.95 GiB`). Tokenized `task_d` (`4,096` tok) preserved intact ([`reports/phase21/stage3_preflight_report.json`](reports/phase21/stage3_preflight_report.json)). |
| **P21.9 Sealed Head-to-Head Evaluation** | **EXPERIMENTAL** | Identical deterministic benchmark comparing `pilot_v1` vs `phase21_main_sft` (`6` sealed circuits + `25` board tasks) recorded in [`reports/phase21/sealed_benchmark.json`](reports/phase21/sealed_benchmark.json). |
| **P21.10 Release Packaging & Verification** | **PASS** | Release frozen to [`adapters/PCB_LLM_PHASE21_MAIN_SFT`](adapters/PCB_LLM_PHASE21_MAIN_SFT/) with `SHA256SUMS.txt` and [`reports/phase21/reproducibility_manifest.json`](reports/phase21/reproducibility_manifest.json). |

---

## 2. Exact Evaluation Comparison (`pilot_v1` vs `PCB_LLM_PHASE21_MAIN_SFT`)

### Circuit Generation (`evaluation.jsonl`, `n=6`, deterministic KiCad 10 verifier)

| Metric | `pilot_v1` (`PCB_LLM_RELEASE_v1`) | `phase21_main_sft` | Status vs Gate |
|---|---:|---:|---|
| AST Syntax Valid | **100.0%** (`6/6`) | 66.67% (`4/6`) | Regressed |
| Component Selection Accuracy | **94.44%** | 66.67% | Regressed (`gate: false`) |
| Pin Bounds Valid | **50.0%** (`3/6`) | 33.33% (`2/6`) | Regressed |
| IR Compile Rate | **50.0%** (`3/6`) | 33.33% (`2/6`) | Regressed |
| Live SKiDL Exec Compile Rate | 0.0% (`0/6`) | **16.67%** (`1/6`) | Improved (`gate: true`) |
| Connectivity Equivalence Rate | **16.67%** (`1/6`) | 0.0% (`0/6`) | Regressed |
| KiCad 10 CLI ERC Pass Rate | **16.67%** (`1/6`) | 0.0% (`0/6`) | Regressed (`gate: false`) |

### Sealed Board Architecture Tasks (`sealed_board_benchmark.jsonl`, `n=25`)

| Metric | `pilot_v1` | `phase21_main_sft` | Notes |
|---|---:|---:|---|
| Overall JSON Valid Rate | 0.0% (`0/25`) | **40.0% (`10/25`)** | Major gain on structured JSON output |
| Overall Pydantic Schema Valid Rate | 0.0% (`0/25`) | **16.0% (`4/25`)** | `task_b` reached **80.0% (`4/5`)** schema valid |
| `task_c / e / f` JSON Valid Rate | 0.0% | **40.0%** each | Valid JSON, partial Pydantic schema mismatch |
| Overall Domain Verified Rate | 0.0% | **0.0%** | Remaining failures from 1,024-tok cutoff & omitted sub-fields |

---

## 3. Observed Limitations & Concrete Next Remediation

1. **Sequential Forgetting & `abijah` Netlist Bias:** Stage 1 sampled `480/2,380` rows (`~18%` of 1 epoch, dominated 97.3% by external netlist style) before Stage 2 switched 85% of batches to JSON board targets with only 15% circuit replay, causing `net_1..net_55` / `part_1..part_14` decoding loops on LDO tasks (`eval_001`, `eval_002`).  
   *Fix:* Run full `1–2` epochs over Stage 1 (`>=2,400` micro-steps) with higher golden circuit weight + `35–50%` Stage 1 replay during Stage 2 (or train a unified balanced mixture / merge adapters cleanly).
2. **Board Generation Length Cutoff (`1024` tokens):** `15/25` board JSONs failed strictly due to mid-object token exhaustion at ~`3,100` chars (`Unterminated string`). Increase `max_new_tokens_board` to `2048`.
3. **Evaluation Prompt Schema & Pinout Alignment:** Include exact `BoardPowerTreeIR` / `SignalMapIR` / 9-sheet JSON contract hints (matching training system/user schema specs) and component pinout + KiCad symbol IDs in `Verified Components`.
4. **Stage 3 Hardware Requirement:** Train Stage 3 (`task_d`, `4,096` tokens) on a `>=16–24 GB` VRAM GPU using the already-verified tokenized dataset in [`data/phase21/stage3_long_context/task_d/`](data/phase21/stage3_long_context/task_d/).
