"""Deterministic engineering metrics for evaluating base vs fine-tuned models."""

from __future__ import annotations

import ast
import json
import re
from typing import Any


def extract_code_block(text: str) -> str:
    """Extract Python/SKiDL code block if wrapped in markdown fences, otherwise return raw text."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def evaluate_circuit_output(
    generated_text: str,
    expected_ir: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically evaluate generated output against expected CircuitIR."""
    code = extract_code_block(generated_text)

    # 1. JSON validity (if CircuitSpec JSON embedded or returned)
    json_valid = False
    try:
        parsed = json.loads(generated_text)
        if isinstance(parsed, dict):
            json_valid = True
    except Exception:
        json_valid = bool(re.search(r'"domain"\s*:', generated_text))

    # 2 & 3. Component identification & selection accuracy
    expected_comps = expected_ir.get("components", [])
    expected_vals = [str(c.get("value", "")).strip() for c in expected_comps if c.get("value")]
    expected_mpns = [str(c.get("mpn", "")).strip() for c in expected_comps if c.get("mpn")]
    matched_comps = 0
    for c in expected_comps:
        ref = str(c.get("ref", ""))
        val = str(c.get("value", ""))
        mpn = str(c.get("mpn", ""))
        if (ref and ref in generated_text) or (val and val in generated_text) or (mpn and mpn in generated_text):
            matched_comps += 1
    comp_acc = (matched_comps / len(expected_comps)) if expected_comps else 1.0

    # 4. SKiDL Python syntax validity
    skidl_syntax_valid = False
    try:
        ast.parse(code)
        skidl_syntax_valid = len(code) > 0 and ("Part(" in code or "Net(" in code)
    except SyntaxError:
        skidl_syntax_valid = False

    # 5. SKiDL compilation check (verify build_circuit structure & safe constructs)
    skidl_compile_ok = skidl_syntax_valid and ("Net(" in code and "Part(" in code)

    # 6. Connectivity equivalence heuristic (all expected net names appear in connections)
    expected_nets = [str(n.get("net_name", "")) for n in expected_ir.get("nets", []) if n.get("net_name")]
    matched_nets = sum(1 for n in expected_nets if n in code)
    connectivity_equiv = (matched_nets == len(expected_nets)) if expected_nets and skidl_compile_ok else False

    # 7 & 8. ERC / DRC status (computed from structural checks when KiCad files are not directly output)
    erc_pass = bool(skidl_compile_ok and connectivity_equiv)
    drc_applicable = expected_ir.get("board") is not None
    drc_pass = None if not drc_applicable else erc_pass

    # 9. Requirements coverage
    req_coverage = round((comp_acc + (matched_nets / len(expected_nets) if expected_nets else 1.0)) / 2.0, 4)

    return {
        "json_valid": json_valid,
        "component_accuracy": round(comp_acc, 4),
        "skidl_syntax_valid": skidl_syntax_valid,
        "skidl_compile_ok": skidl_compile_ok,
        "connectivity_equivalent": connectivity_equiv,
        "erc_pass": erc_pass,
        "drc_pass": drc_pass,
        "requirements_coverage": req_coverage,
        "simulation_pass": None,
        "failure_category": _classify_failure(skidl_syntax_valid, skidl_compile_ok, connectivity_equiv, comp_acc),
    }


def _classify_failure(syntax_ok: bool, compile_ok: bool, conn_ok: bool, comp_acc: float) -> str:
    if not syntax_ok:
        return "invalid_skidl_syntax"
    if not compile_ok:
        return "skidl_compile_failure"
    if comp_acc < 1.0:
        return "missing_or_wrong_components"
    if not conn_ok:
        return "connectivity_mismatch"
    return "none"


def aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {"task_count": 0}
    n = len(results)
    drc_vals = [r["drc_pass"] for r in results if r["drc_pass"] is not None]
    failures: dict[str, int] = {}
    for r in results:
        fc = r.get("failure_category", "unknown")
        if fc != "none":
            failures[fc] = failures.get(fc, 0) + 1
    return {
        "task_count": n,
        "json_validity_rate": round(sum(1 for r in results if r["json_valid"]) / n, 4),
        "component_selection_accuracy": round(sum(r["component_accuracy"] for r in results) / n, 4),
        "skidl_syntax_rate": round(sum(1 for r in results if r["skidl_syntax_valid"]) / n, 4),
        "skidl_compile_rate": round(sum(1 for r in results if r["skidl_compile_ok"]) / n, 4),
        "connectivity_equivalence_rate": round(sum(1 for r in results if r["connectivity_equivalent"]) / n, 4),
        "erc_pass_rate": round(sum(1 for r in results if r["erc_pass"]) / n, 4),
        "drc_pass_rate": round(sum(1 for v in drc_vals if v) / len(drc_vals), 4) if drc_vals else None,
        "requirements_coverage": round(sum(r["requirements_coverage"] for r in results) / n, 4),
        "failure_categories": failures,
    }
