"""Typer CLI (`pcbtrain`) covering Phases 12 through 20."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from transformers import AutoTokenizer

from src.adapter_export.packager import AdapterPackager
from src.baseline_evaluation.runner import BaselineEvaluator
from src.checkpoints.manager import CheckpointManager
from src.compatibility.estimator import estimate_resources
from src.config import TrainingEngineConfig
from src.evaluation.comparator import AdapterEvaluator
from src.formatters.sft_builder import SftDatasetBuilder
from src.hardware_detection.gpu_check import inspect_hardware
from src.inference.tester import AdapterInferenceTester
from src.model_registry.inspector import inspect_model
from src.smoke_testing.runner import SmokeTestRunner
from src.tokenization.tokenizer_pipeline import TokenizationPipeline
from src.training.sft_trainer import QloraSftTrainer
from src.training_readiness.auditor import TrainingReadinessAuditor

app = typer.Typer(help="PCB_LLM_TRAINING_ENGINE — QLoRA Training, Evaluation & Adapter Packaging CLI")
model_app = typer.Typer(help="Model inspection commands")
hardware_app = typer.Typer(help="Hardware & CUDA inspection commands")
dataset_app = typer.Typer(help="Dataset readiness, SFT preparation & tokenization commands")
baseline_app = typer.Typer(help="Original model baseline evaluation")
train_app = typer.Typer(help="QLoRA SFT training & resume commands")
checkpoint_app = typer.Typer(help="Checkpoint inspection commands")
report_app = typer.Typer(help="Report generation commands")

app.add_typer(model_app, name="model")
app.add_typer(hardware_app, name="hardware")
app.add_typer(dataset_app, name="dataset")
app.add_typer(baseline_app, name="baseline")
app.add_typer(train_app, name="train")
app.add_typer(checkpoint_app, name="checkpoint")
app.add_typer(report_app, name="report")


def _cfg() -> TrainingEngineConfig:
    cfg = TrainingEngineConfig()
    cfg.ensure_directories()
    return cfg


def _resolve_model_path(cfg: TrainingEngineConfig, model_path: str | None) -> str:
    m_cfg = cfg.load_yaml("model.yaml")
    resolved = model_path or m_cfg.get("model_path")
    if not resolved:
        typer.echo("Error: model_path is null in configs/model.yaml and --model-path was not provided.", err=True)
        raise typer.Exit(code=2)
    return str(resolved)


@model_app.command("inspect")
def cmd_model_inspect(
    model_path: str | None = typer.Option(None, help="Local model directory or HuggingFace ID"),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    report = inspect_model(resolved)
    out = cfg.reports_dir / "model_inspection_report.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(report.model_dump_json(indent=2))


@hardware_app.command("inspect")
def cmd_hardware_inspect(
    model_path: str | None = typer.Option(None, help="Optional model path for VRAM estimation"),
) -> None:
    cfg = _cfg()
    hw = inspect_hardware(cfg.root_dir)
    payload: dict[str, object] = {"hardware": hw.model_dump()}
    m_cfg = cfg.load_yaml("model.yaml")
    target = model_path or m_cfg.get("model_path")
    if target:
        m_rep = inspect_model(target)
        est = estimate_resources(m_rep, hw)
        payload["resource_estimate"] = est.model_dump()
    (cfg.reports_dir / "hardware_compatibility_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    typer.echo(json.dumps(payload, indent=2))


@dataset_app.command("audit")
def cmd_dataset_audit(mode: str = typer.Option("SMOKE_TEST", help="SMOKE_TEST | PILOT_TRAINING | MAIN_TRAINING")) -> None:
    cfg = _cfg()
    report = TrainingReadinessAuditor(cfg).audit(mode=mode)
    typer.echo(json.dumps({k: v for k, v in report.items() if k != "rejected_details"}, indent=2))
    if not report["gate_passed"]:
        raise typer.Exit(code=1)


@dataset_app.command("prepare")
def cmd_dataset_prepare(
    task: str = typer.Option("circuit_generation", help="circuit_generation | requirements_understanding | circuit_interpretation"),
    include_general_mix: bool = typer.Option(False, help="Include general Python instruction mix"),
) -> None:
    cfg = _cfg()
    manifest = SftDatasetBuilder(cfg).build_task_dataset(task=task, include_general_mix=include_general_mix)
    typer.echo(json.dumps(manifest, indent=2))


@dataset_app.command("tokenize")
def cmd_dataset_tokenize(
    task: str = typer.Option("circuit_generation"),
    split: str = typer.Option("train"),
    model_path: str | None = typer.Option(None),
    max_seq_length: int = typer.Option(2048),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    tokenizer = AutoTokenizer.from_pretrained(resolved)
    in_file = cfg.training_data_dir / "prepared" / f"{task}_{split}.jsonl"
    out_file = cfg.training_data_dir / "tokenized" / f"{task}_{split}_tokenized.jsonl"
    stats = TokenizationPipeline(cfg, max_seq_length=max_seq_length).process_jsonl(in_file, out_file, tokenizer)
    typer.echo(json.dumps(stats, indent=2))


def _load_base_for_eval(resolved: str):
    from transformers import AutoModelForCausalLM
    from src.qlora.config_builder import resolve_model_load_kwargs

    kwargs, is_q, device = resolve_model_load_kwargs(resolved, use_4bit=True)
    mdl = AutoModelForCausalLM.from_pretrained(resolved, **kwargs)
    if not is_q:
        mdl.to(device)
    mdl.eval()
    return mdl


@baseline_app.command("run")
def cmd_baseline_run(model_path: str | None = typer.Option(None), max_new_tokens: int = typer.Option(128)) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    tester = AdapterInferenceTester()

    tok = AutoTokenizer.from_pretrained(resolved)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    mdl = _load_base_for_eval(resolved)
    res = BaselineEvaluator(cfg).run_baseline(
        generate_fn=lambda p: tester.generate(mdl, tok, p, max_new_tokens=max_new_tokens),
        model_id=resolved,
    )
    typer.echo(json.dumps(res["aggregate_metrics"], indent=2))


@app.command("smoke-test")
def cmd_smoke_test(
    model_path: str | None = typer.Option(None),
    train_tokenized: Path = typer.Option(Path("training_data/tokenized/circuit_generation_train_tokenized.jsonl")),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    t_path = train_tokenized if train_tokenized.is_absolute() else (cfg.root_dir / train_tokenized)
    report = SmokeTestRunner(cfg).run_smoke_test(resolved, t_path)
    typer.echo(json.dumps(report, indent=2))
    if not report["smoke_test_passed"]:
        raise typer.Exit(code=1)


@train_app.command("sft")
def cmd_train_sft(
    model_path: str | None = typer.Option(None),
    task: str = typer.Option("circuit_generation"),
    run_id: str | None = typer.Option(None),
    max_steps: int | None = typer.Option(None),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    t_path = cfg.training_data_dir / "tokenized" / f"{task}_train_tokenized.jsonl"
    v_path = cfg.training_data_dir / "tokenized" / f"{task}_validation_tokenized.jsonl"
    res = QloraSftTrainer(cfg).train(resolved, t_path, v_path if v_path.exists() else None, run_id=run_id, max_steps_override=max_steps)
    typer.echo(json.dumps(res, indent=2))


@train_app.command("resume")
def cmd_train_resume(
    run_id: str = typer.Option(...),
    model_path: str | None = typer.Option(None),
    task: str = typer.Option("circuit_generation"),
    max_steps: int | None = typer.Option(None),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    t_path = cfg.training_data_dir / "tokenized" / f"{task}_train_tokenized.jsonl"
    res = QloraSftTrainer(cfg).train(resolved, t_path, resume_from_run=run_id, max_steps_override=max_steps)
    typer.echo(json.dumps(res, indent=2))


@train_app.command("status")
def cmd_train_status(run_id: str = typer.Option(...)) -> None:
    cfg = _cfg()
    hist = cfg.experiments_dir / "sft_runs" / run_id / "training_history.json"
    if not hist.exists():
        typer.echo(f"No training history found for run_id={run_id}", err=True)
        raise typer.Exit(code=1)
    typer.echo(hist.read_text(encoding="utf-8"))


@checkpoint_app.command("list")
def cmd_checkpoint_list(run_id: str | None = typer.Option(None)) -> None:
    cfg = _cfg()
    ckpts = CheckpointManager(cfg.checkpoints_dir).list_checkpoints(run_id)
    typer.echo(json.dumps(ckpts, indent=2))


@app.command("evaluate")
def cmd_evaluate(
    model_path: str | None = typer.Option(None),
    adapter_path: Path = typer.Option(...),
    max_new_tokens: int = typer.Option(128),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    tester = AdapterInferenceTester()
    import gc
    import torch

    tok = AutoTokenizer.from_pretrained(resolved)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    evaluator = AdapterEvaluator(cfg)
    base_mdl = _load_base_for_eval(resolved)
    base_outputs: dict[str, str] = {}
    base_res = evaluator.baseline_runner.run_baseline(
        generate_fn=lambda p: base_outputs.setdefault(p, tester.generate(base_mdl, tok, p, max_new_tokens=max_new_tokens)),
        model_id=resolved,
        output_path=cfg.experiments_dir / "baseline" / "base_model_baseline.json",
    )
    del base_mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ft_mdl, ft_tok = tester.load_model_and_adapter(resolved, adapter_path)
    res = evaluator.compare(
        base_generate_fn=lambda p: base_outputs[p],
        trained_generate_fn=lambda p: tester.generate(ft_mdl, ft_tok, p, max_new_tokens=max_new_tokens),
        model_id=resolved,
        adapter_path=str(adapter_path),
    )
    typer.echo(json.dumps(res, indent=2))


@app.command("export-adapter")
def cmd_export_adapter(
    model_path: str | None = typer.Option(None),
    adapter_path: Path = typer.Option(...),
    run_dir: Path = typer.Option(...),
    release_name: str = typer.Option("PCB_LLM_RELEASE_v1"),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    rel = AdapterPackager(cfg).package_release(resolved, adapter_path, run_dir, release_name=release_name)
    typer.echo(f"Packaged release at: {rel.as_posix()}")


@app.command("inference-test")
def cmd_inference_test(
    model_path: str | None = typer.Option(None),
    adapter_path: Path = typer.Option(...),
) -> None:
    cfg = _cfg()
    resolved = _resolve_model_path(cfg, model_path)
    res = AdapterInferenceTester().run_validation_suite(resolved, adapter_path)
    typer.echo(json.dumps(res, indent=2))


@report_app.command("generate")
def cmd_report_generate() -> None:
    cfg = _cfg()
    reports = sorted(p.name for p in cfg.reports_dir.glob("*.json"))
    typer.echo(json.dumps({"reports_dir": cfg.reports_dir.as_posix(), "available_reports": reports}, indent=2))


if __name__ == "__main__":
    app()
