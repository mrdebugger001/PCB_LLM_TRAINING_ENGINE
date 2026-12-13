# PCB LLM Training Engine project memory

Reviewed 2026-12-13. Runtime checks and test results refer to the 2026-12-12 project review and startup. Saved corpus and training metrics refer to their originating reports.

The workspace contains two independent Python 3.12 virtual environments on Windows. Run commands from the owning engine folder because both packages use the top-level name `src`. The workspace root [project memory](../PROJECT_CONTEXT_MEMORY.md) describes the connection between the engines.

## Role and current state

Owns dataset readiness checks, supervised fine-tuning, adapter evaluation and release packaging, and the local PCB Design AI Studio. The pilot remains the default circuit adapter.

The `pcbtrain` CLI in `src/cli/main.py` exposes model and hardware inspection, dataset audit/prepare/tokenize, pilot smoke tests, SFT training/resume/status, checkpoints, evaluation, adapter export and reporting. `src/config.py` resolves the sibling data engine. `src/web_ui/server.py` hosts a local inference and SKiDL compilation interface. Its default adapter is the pilot `PCB_LLM_RELEASE_v1`.

The processing chain is `src/dataset_loader/` and `src/training_readiness/` → `src/formatters/` → `src/tokenization/` → `src/training/` and `src/qlora/` → `src/checkpoints/` → `src/evaluation/` and `src/adapter_export/`. Model inspection and GPU checks are in `src/model_registry/`, `src/hardware_detection/` and `src/compatibility/`. Tokenization uses the model's chat template, assistant-only label masking (`-100`) and explicit rejection of samples over the sequence cap.

**Phase 21 saved audit:** `reports/phase21/dataset_audit.json` reports 3,762 eligible wired circuits of 8,130 inspected, 4,368 rejected with recorded reasons, 182 clean V3 boards and passing checks for 10 manifest hashes, minimum sample thresholds, split isolation and sealed-evaluation exclusion. The 3,762 include 102 local golden and 3,660 Abijah-derived circuits. Eligibility does not mean all examples fit the chosen context length.

**Phase 21 saved curriculum:** `data/phase21/curriculum_manifest.json` reports Stage 1 at 1,536 tokens with 2,380 train, 324 validation and 337 isolated test examples. Stage 2 has 859 balanced train and 171 validation examples across Tasks A/B/C/E/F with 15% Stage 1 replay. Task D is prepared for 4,096-token Stage 3, and Task G's four rows are held out. Both manifest hashes and no-silent-truncation rules are recorded.

**Phase 21 saved training:** Stage 1 ran 480 microsteps and 60 optimizer steps with best validation loss 0.322837 and peak GPU use 7,730.71 MB. Stage 2 warm-started from Stage 1, ran 320 microsteps and 40 optimizer steps with best validation loss 0.418164 and peak 7,606.06 MB. Stage 3 was deferred after a 4,096-token CUDA out-of-memory preflight on the 8 GB GPU. These are historical saved run metrics, not a new training run from this review.

**Release decision:** `reports/phase21/sealed_benchmark.json` compares the pilot with the Phase 21 main adapter on 6 sealed circuits and 25 board tasks. Phase 21 improved board JSON validity from 0% to 40% and schema validity from 0% to 16%, while domain-verified board outputs remained 0%. Circuit component-selection accuracy fell from 94.44% to 66.67%, connectivity equivalence from 16.67% to 0%, and ERC pass from 16.67% to 0%. The report explicitly sets `accepted: false` and `EXPERIMENTAL`. Treat these percentages carefully because the evaluation sets are small.

## Runtime

- **Observed:** Windows, Python 3.12.10, `uv` 0.13.15, and two `.venv` environments. `pyproject.toml` and `uv.lock` live in each engine. `uv sync --locked --check --extra dev` found no changes needed. The data environment has 80 compatible packages and the training environment 66.
- **Observed:** Data-side key packages include Pydantic 2, SQLAlchemy, PyArrow, datasets, NetworkX, SKiDL 3.0.0, kiutils, Typer and pytest. Training-side packages include PyTorch 2.11.0+cu128, Transformers 5.27.0, PEFT 0.22.0, TRL 1.20.0, Accelerate 1.16.0 and bitsandbytes 0.50.2.
- **Observed:** NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM and about 15.3 GB system RAM. CUDA tensor multiplication and NF4 quantization/dequantization passed. The configured base model `unsloth/DeepSeek-R1-0528-Qwen3-8B-bnb-4bit` at revision `6115346c3f9243e44d9fcf2737ff78ec59d535b2` is cached locally. Its config, tokenizer and Safetensors could be opened offline.
- **Observed later on 2026-12-12:** Ollama 0.40.21 was installed from the signed `C:/Users/rudra/Downloads/OllamaSetup.exe` into `C:/Users/rudra/AppData/Local/Programs/Ollama`. Its local API responded at `127.0.0.1:11434`, and the existing `hf.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF:Q4_K_XL` 5.1 GB model generated a response on the RTX 4060. The Ollama GGUF is used for inference; the separately cached Safetensors model is used for Python QLoRA training.

The last full training engine check passed 15 tests in 44.71 seconds and emitted 17 dependency warnings.


## Training and evaluation contracts

- `configs/dataset.yaml` resolves the sibling data engine. The pilot builder and Phase 21 curriculum are separate paths. Start at `src/dataset_loader/loader.py`, `src/training_readiness/auditor.py`, `src/formatters/sft_builder.py` and `src/formatters/phase21_curriculum.py`. Review the readiness mode before interpreting a pass.
- Preserve the chat template, pinned revision, token budget and assistant-only loss masking. Preprocessing emits input IDs, attention masks and labels. Prompt and padding labels use `-100`. Keep overlength rows available for separate review. An audit count, formatted sample count and tokenized training count refer to different stages.
- The Phase 21 profile is in `configs/phase21/main_training.yaml` and each stage YAML. LoRA rank 8, alpha 16, dropout 0.05, q/k/v/o projections, BF16 where supported, micro-batch 1 and accumulation 8 describe the recorded local runs. The Phase 21 trainer freezes base weights, uses gradient checkpointing and can compute loss in token chunks to reduce memory. Review memory measurements when changing context length or quantization.
- `src/checkpoints/manager.py` is the checkpoint boundary. Inspect saved metadata and the checkpoint implementation before resuming. Use training checkpoints for optimizer and scheduler continuation. Packaged adapter weights are useful for inference and warm starts. Keep the run ID, model revision, stage config, curriculum hashes and selection rationale with each release.
- `src/evaluation/phase21_evaluator.py` grades syntax, component selection, pin bounds, IR and live SKiDL compilation, connectivity and KiCad ERC separately. Its board checks track parseable JSON, Pydantic schema validity and domain validation separately. Preserve the sealed circuit and board sets, identical comparison settings and individual denominators when changing acceptance criteria or comparing adapters.

## Commands and effects

Run from this engine folder in PowerShell.

```powershell
.\.venv\Scripts\pcbtrain.exe --help
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --tb=short
.\.venv\Scripts\python.exe scripts/launch_web_ui.py --no-browser
Invoke-RestMethod http://127.0.0.1:8765/api/status
uv sync --locked --check --extra dev
```

| Workflow | Where to start |
| --- | --- |
| Pilot readiness and preparation | `pcbtrain dataset audit`, `dataset prepare` and `dataset tokenize`. These workflows can write reports or prepared data. |
| Pilot train and resume | `pcbtrain smoke-test`, `train sft`, `train resume`, `train status` and `checkpoint list`. Use help for file and run arguments. |
| Phase 21 | `scripts/run_phase21_pipeline.py --help`. The runner accepts `--audit`, `--curriculum`, `--smoke`, `--stage1`, `--stage2`, `--stage3-preflight`, `--evaluate` and stage step overrides. Requested phases run in that order. Audit and curriculum write outputs. Evaluation also packages the candidate and rewrites release reports and checksums. |
| Inspect model and GPU | `pcbtrain model inspect` and `hardware inspect`. Read `src/model_registry/inspector.py` and `src/hardware_detection/gpu_check.py` when changing model discovery or resource checks. |

## Studio and Ollama

- Studio normally serves on `127.0.0.1:8765`. The launcher loads the cached Transformers model and default pilot adapter in the background. `/api/status` reports `loading`, `ready` or an error. A successful page request only verifies the HTTP server. The 2026-12-12 startup reached `ready` with `PCB_LLM_RELEASE_v1`.
- `src/web_ui/server.py` owns the generation, file listing, file read/save, compilation and folder-opening endpoints. Generated SKiDL lands in this engine's `outputs/`. Compilation calls the sibling data engine's Python and compiler, producing files under its `data/artifacts/compiled_kicad/`. Verify the selected adapter, compiler path, output JSON and KiCad reports when a generation or compile fails. Do not treat model-generated source or a successful compile as evidence of electrical correctness.
- Ollama 0.40.21 served its separately stored GGUF on `127.0.0.1:11434` and generated a response in the setup check. Studio uses Transformers and PEFT. The installed Ollama model is a separate inference artifact. If both engines load models on the 8 GB GPU, check VRAM before diagnosing an out-of-memory error. Current process state can change between sessions.

## Release evidence and remaining work

| Artifact | How to interpret it |
| --- | --- |
| `adapters/PCB_LLM_RELEASE_v1` | Pilot baseline and Studio default. Preserve for like-for-like comparison. |
| `adapters/PCB_LLM_PHASE21_STAGE1`, `PCB_LLM_PHASE21_STAGE2` | Recorded stage snapshots. Stage 2 warm-started from Stage 1. |
| `adapters/PCB_LLM_PHASE21_MAIN_SFT` | Experimental candidate, with evaluation, training metrics and checksums. |
| `reports/phase21/sealed_benchmark.json` | Release decision and matched comparison. The pilot's earlier scores in other reports use different checks, so use this file when comparing the adapters. |
| `reports/phase21/stage3_preflight_report.json` | Context-length and VRAM limit observed for 4,096-token training. Stage 3 data remains available. |

The completion report proposes testing greater Stage 1 coverage and circuit replay, a larger board generation budget, and clearer prompt schema and pinout contracts. Those are hypotheses to test against the same evaluation protocol. The roadmap's board orchestration, verifier-driven alignment, repair loop and merged GGUF deployment are future work. Start with `PHASE21_COMPLETION_REPORT.md`, `IMPLEMENTATION_REPORT.md`, `reports/phase21/reproducibility_manifest.json` and the sibling [data engine memory](../PCB_DATA_ENGINE/PROJECT_MEMORY.md). Update this file when a run, model revision, dataset contract or release decision changes.

