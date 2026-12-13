# PCB_LLM_TRAINING_ENGINE

Independent QLoRA Supervised Fine-Tuning, Evaluation, and Adapter Packaging Engine for Autonomous PCB Design AI.

Consumes verified datasets exported by `../PCB_DATA_ENGINE/` without modifying or duplicating the dataset collection pipeline.

## Setup
```powershell
python -m uv sync --extra dev
```

## CLI
```powershell
.venv\Scripts\python.exe -m src.cli.main --help
```
