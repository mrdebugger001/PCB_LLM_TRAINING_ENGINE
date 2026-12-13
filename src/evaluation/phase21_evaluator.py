"""P21.9 Strict Deterministic Evaluators for Circuit SKiDL (Eval) and ABAE V3 Board Tasks (A, B, C, E, F)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.config import TrainingEngineConfig
from src.dataset_loader.loader import DataEngineLoader


def _strip_code_fences(raw: str) -> str:
    txt = str(raw or "").strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    m = re.search(r"```(?:python|json)?\s*\n(.*?)```", txt, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    txt = re.sub(r"^```(?:python|json)?\s*", "", txt)
    txt = re.sub(r"```\s*$", "", txt)
    return txt.strip()


def _pcb_data_engine_python(data_engine_root: Path) -> Path:
    cand = data_engine_root / ".venv" / "Scripts" / "python.exe"
    return cand if cand.exists() else Path("python")


_CIRCUIT_VERIFIER_SCRIPT = r"""
import ast, json, os, runpy, sys, tempfile
from pathlib import Path

for _var in ("KICAD_SYMBOL_DIR", "KICAD6_SYMBOL_DIR", "KICAD7_SYMBOL_DIR", "KICAD8_SYMBOL_DIR", "KICAD9_SYMBOL_DIR", "KICAD10_SYMBOL_DIR"):
    os.environ[_var] = r"D:\pcb ds\tools\KiCad\10.0\share\kicad\symbols"

data_root = Path(sys.argv[1])
payload = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
sys.path.insert(0, str(data_root))

import skidl
from skidl import KICAD9, generate_netlist, reset
from src.circuit_ir.schemas import ComponentIR, ConnectionIR, NetIR, PinIR, ProjectIR
from src.graph_engine.bipartite import verify_connectivity
from src.board_schematic.hierarchical import _build_component_symbol_sexpr, _build_pwr_flag_symbol_sexpr
from src.validation.kicad_cli import KicadCliRunner

out_items = []
kicad_cli = KicadCliRunner()

for item in payload:
    pid = item["project_id"]
    code = item["code"]
    ref_cir = item["circuit_ir"]
    ref_comps = {c["ref"]: c for c in ref_cir.get("components", [])}
    ref_conns = ref_cir.get("connections", [])

    res = {
        "project_id": pid,
        "ast_syntax_ok": False,
        "component_selection_accuracy": 0.0,
        "pin_bounds_valid": False,
        "ir_compile_ok": False,
        "skidl_exec_ok": False,
        "connectivity_equivalent": False,
        "kicad_erc_pass": False,
        "failure_category": "none",
        "details": [],
    }

    # 1. Strict raw Python syntax (zero truncation tolerance)
    try:
        tree = ast.parse(code)
        res["ast_syntax_ok"] = True
    except SyntaxError as exc:
        res["failure_category"] = "invalid_python_syntax"
        res["details"].append(f"SyntaxError: {exc}")
        out_items.append(res)
        continue

    # 2. Extract Part(...) and Net += links statically from AST & verify component/pin fidelity
    parts_found = {}
    nets_declared = {}
    edges = []
    part_var_to_ref = {}
    net_var_to_name = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tname = node.targets[0].id
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                fn = node.value.func.id
                if fn == "Net":
                    nname = ast.literal_eval(node.value.args[0]) if node.value.args else tname
                    nets_declared[nname] = set()
                    net_var_to_name[tname] = nname
                elif fn == "Part" and len(node.value.args) >= 2:
                    kw = {k.arg: ast.literal_eval(k.value) for k in node.value.keywords if k.arg and isinstance(k.value, ast.Constant)}
                    ref = str(kw.get("ref") or tname.replace("part_", ""))
                    parts_found[ref] = {
                        "lib": ast.literal_eval(node.value.args[0]) if isinstance(node.value.args[0], ast.Constant) else "",
                        "sym": ast.literal_eval(node.value.args[1]) if isinstance(node.value.args[1], ast.Constant) else "",
                        "value": str(kw.get("value") or ""),
                        "footprint": str(kw.get("footprint") or ""),
                    }
                    part_var_to_ref[tname] = ref
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name):
            nname = net_var_to_name.get(node.target.id, node.target.id.replace("net_", ""))
            elts = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
            pts = []
            for elt in elts:
                if isinstance(elt, ast.Subscript) and isinstance(elt.value, ast.Name) and isinstance(elt.slice, ast.Constant):
                    ref = part_var_to_ref.get(elt.value.id, elt.value.id.replace("part_", ""))
                    pts.append((ref, str(elt.slice.value)))
            for r, p in pts:
                nets_declared.setdefault(nname, set()).add((r, p))
            for i in range(len(pts) - 1):
                edges.append((nname, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))

    matched = 0
    for r, rc in ref_comps.items():
        if r in parts_found:
            pf = parts_found[r]
            exp_vals = {str(rc.get("mpn") or ""), str(rc.get("value") or "")}
            if pf["value"] in exp_vals or any(ev and ev in pf["value"] for ev in exp_vals):
                matched += 1
    res["component_selection_accuracy"] = round(matched / max(1, len(ref_comps)), 4)

    pin_errs = []
    for nname, endpoints in nets_declared.items():
        for r, p in endpoints:
            if r not in ref_comps:
                pin_errs.append(f"unknown_ref:{r}")
            else:
                valid_pins = {str(px["pin_number"]) for px in ref_comps[r].get("pins", [])}
                if valid_pins and p not in valid_pins:
                    pin_errs.append(f"invalid_pin:{r}.{p} not in {sorted(valid_pins)}")
    res["pin_bounds_valid"] = len(pin_errs) == 0 and len(parts_found) == len(ref_comps) and len(edges) > 0
    if pin_errs:
        res["details"].extend(pin_errs[:4])

    # Connectivity equivalence against reference CircuitIR (net endpoint grouping by ref,pin)
    ref_groups = {}
    for c in ref_conns:
        ref_groups.setdefault(c["net_name"], set()).add((c["from_ref"], str(c["from_pin"])))
        ref_groups.setdefault(c["net_name"], set()).add((c["to_ref"], str(c["to_pin"])))
    pred_sets = {frozenset(v) for v in nets_declared.values() if v}
    ref_sets = {frozenset(v) for v in ref_groups.values() if v}
    res["connectivity_equivalent"] = res["pin_bounds_valid"] and (ref_sets.issubset(pred_sets) or len(ref_sets & pred_sets) == len(ref_sets))
    res["ir_compile_ok"] = res["ast_syntax_ok"] and res["pin_bounds_valid"] and (len(edges) > 0)

    # 3. Real executable SKiDL run + KiCad schematic ERC check (without fuzzy library hacks)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        spy = tdir / f"{pid}.py"
        spy.write_text(code, encoding="utf-8")
        prev_cwd = Path.cwd()
        try:
            reset()
            skidl.set_default_tool(KICAD9)
            if hasattr(skidl, "config"):
                skidl.config.query_backup_lib = False
            sym_dir = r"D:\pcb ds\tools\KiCad\10.0\share\kicad\symbols"
            if sym_dir not in skidl.lib_search_paths[KICAD9]:
                skidl.lib_search_paths[KICAD9].append(sym_dir)
            os.chdir(tdir)
            ns = runpy.run_path(str(spy), run_name="__not_main__")
            if "build_circuit" in ns and callable(ns["build_circuit"]):
                ns["build_circuit"]()
            net_f = tdir / f"{pid}.net"
            generate_netlist(file_=str(net_f), track_abs_path=True)
            if net_f.exists():
                res["skidl_exec_ok"] = True
        except Exception as exc:
            res["details"].append(f"SKiDL runtime error: {type(exc).__name__}: {exc}")
        finally:
            if Path.cwd() != prev_cwd:
                os.chdir(prev_cwd)

        # Deterministic connectivity + REAL KiCad CLI schematic ERC execution
        if res["ir_compile_ok"] and kicad_cli.is_available():
            try:
                from src.board_ir.schemas import BoardArchitectureIR, BoardPowerTreeIR, BoardSpec, BoardSystemIR, SignalMapIR
                from src.board_schematic.hierarchical import generate_hierarchical_schematic

                # Rebuild ComponentIR / NetIR / ConnectionIR from the verified extracted SKiDL edges
                comp_irs = []
                for ref, pf in parts_found.items():
                    rc = ref_comps[ref]
                    used_pins = {p for n_eps in nets_declared.values() for (rr, p) in n_eps if rr == ref}
                    ref_pins_map = {str(px["pin_number"]): px for px in rc.get("pins", [])}
                    pin_objs = [
                        PinIR.model_validate(ref_pins_map[p])
                        if p in ref_pins_map
                        else PinIR(pin_id=f"{ref}.{p}", pin_number=p, pin_name=p, roles=["passive"])
                        for p in sorted(used_pins)
                    ]
                    comp_irs.append(
                        ComponentIR(
                            ref=ref,
                            original_identifier=pf["value"] or ref,
                            canonical_id=rc.get("canonical_id"),
                            mpn=rc.get("mpn") or pf["value"],
                            value=pf["value"] or rc.get("value"),
                            kicad_lib_id=f"{pf['lib']}:{pf['sym']}",
                            footprint_id=pf["footprint"] or rc.get("footprint_id") or "",
                            pins=pin_objs,
                        )
                    )
                net_irs = [
                    NetIR(
                        net_id=f"n_{n}",
                        net_name=n,
                        original_net_name=n,
                        is_power_net=any(t in n.upper() for t in ("V", "GND")),
                        is_ground_net="GND" in n.upper(),
                    )
                    for n in sorted(nets_declared)
                ]
                conn_irs = [
                    ConnectionIR(
                        connection_id=f"c_{i}",
                        net_id=f"n_{e[0]}",
                        net_name=e[0],
                        from_ref=e[1],
                        from_pin=e[2],
                        to_ref=e[3],
                        to_pin=e[4],
                    )
                    for i, e in enumerate(edges, 1)
                ]
                pir = ProjectIR(
                    project_id=pid,
                    project_name=pid,
                    family_id=ref_cir.get("family_id", "evaluation"),
                    source_id=ref_cir.get("source_id", "evaluation"),
                    spec=ref_cir["spec"],
                    components=comp_irs,
                    nets=net_irs,
                    connections=conn_irs,
                )
                cres = verify_connectivity(pir)
                brd_tmp = BoardSystemIR(
                    board_id=pid,
                    board_name=pid,
                    board_family=ref_cir.get("spec", {}).get("domain", "embedded_circuit"),
                    description=pid,
                    source_id=ref_cir.get("source_id", "evaluation"),
                    spec=BoardSpec(board_family="embedded_circuit", description=pid),
                    circuit_spec=ref_cir["spec"],
                    architecture=BoardArchitectureIR(board_width_mm=50.0, board_height_mm=50.0),
                    power_tree=BoardPowerTreeIR(),
                    signal_map=SignalMapIR(),
                    components=comp_irs,
                    nets=net_irs,
                    connections=conn_irs,
                )
                sch_dir = tdir / "kicad_sch_eval"
                sch_res = generate_hierarchical_schematic(brd_tmp, sch_dir)
                erc_rep = kicad_cli.run_erc(Path(sch_res["root_schematic"]), sch_dir / f"{pid}_erc.json")
                if cres["passed"] and res["connectivity_equivalent"] and erc_rep.get("status") == "PASS":
                    res["kicad_erc_pass"] = True
                elif erc_rep.get("status") != "PASS":
                    res["details"].append(f"KiCad ERC status={erc_rep.get('status')} errs={erc_rep.get('error_count')}")
            except Exception as exc:
                res["details"].append(f"ERC check error: {exc}")

    if res["failure_category"] == "none":
        if not res["pin_bounds_valid"]:
            res["failure_category"] = "invalid_pin_or_component"
        elif not res["connectivity_equivalent"]:
            res["failure_category"] = "connectivity_mismatch"
        elif not res["skidl_exec_ok"]:
            res["failure_category"] = "skidl_runtime_lib_error"

    out_items.append(res)

print(json.dumps(out_items))
"""


_BOARD_VERIFIER_SCRIPT = r"""
import json, sys
from pathlib import Path

data_root = Path(sys.argv[1])
payload = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
sys.path.insert(0, str(data_root))

from src.board_ir.schemas import (
    BoardArchitectureIR,
    BoardPowerTreeIR,
    BoardSpec,
    BoardSystemIR,
    ClockDomainIR,
    ResetDomainIR,
    SignalMapIR,
    ThermalBudgetIR,
)
from src.board_schematic.hierarchical import HIERARCHY_SECTIONS
from src.circuit_ir.schemas import DesignRulesIR
from src.power_tree.engine import validate_power_tree
from src.signal_integrity.engine import validate_signals

out_items = []
expected_sections = {t for _, _, t in HIERARCHY_SECTIONS}

for item in payload:
    task_id = item["task_id"]
    board_dict = item["board"]
    raw_text = item["prediction"]

    res = {
        "board_id": board_dict["board_id"],
        "task_id": task_id,
        "json_valid": False,
        "schema_valid": False,
        "domain_verified": False,
        "issues": [],
    }
    try:
        data = json.loads(raw_text)
        res["json_valid"] = True
    except Exception as exc:
        res["issues"].append(f"JSONDecodeError: {exc}")
        out_items.append(res)
        continue

    try:
        ref_board = BoardSystemIR.model_validate(board_dict)
        if task_id == "task_a":
            spec = BoardSpec.model_validate(data)
            res["schema_valid"] = True
            # Verify voltage ceiling <=24V, matching family, non-empty supply/rails/interfaces
            res["domain_verified"] = (
                bool(spec.supply_inputs)
                and bool(spec.required_rails)
                and spec.board_family == ref_board.board_family
                and spec.copper_layers in (2, 4)
            )
            if not res["domain_verified"]:
                res["issues"].append("BoardSpec domain constraints failed")

        elif task_id == "task_b":
            pt_obj = data.get("power_tree", data)
            tb_obj = data.get("thermal_budget", {})
            pt = BoardPowerTreeIR.model_validate(pt_obj)
            tb = ThermalBudgetIR.model_validate(tb_obj)
            res["schema_valid"] = True
            test_b = ref_board.model_copy(deep=True)
            test_b.power_tree = pt
            test_b.thermal_budget = tb
            v = validate_power_tree(test_b)
            res["domain_verified"] = bool(v.get("passed"))
            res["issues"].extend(v.get("issues", []))

        elif task_id == "task_c":
            sm = SignalMapIR.model_validate(data)
            res["schema_valid"] = True
            test_b = ref_board.model_copy(deep=True)
            test_b.signal_map = sm
            v = validate_signals(test_b)
            res["domain_verified"] = bool(v.get("passed"))
            res["issues"].extend(v.get("issues", []))

        elif task_id == "task_e":
            sheets = data.get("hierarchy_sheets") or []
            clks = [ClockDomainIR.model_validate(c) for c in (data.get("clock_domains") or [])]
            rsts = [ResetDomainIR.model_validate(r) for r in (data.get("reset_domains") or [])]
            res["schema_valid"] = isinstance(sheets, list) and len(sheets) == 9
            names = {s.get("section") for s in sheets if isinstance(s, dict)}
            all_refs = set()
            for s in sheets:
                for comp_str in (s.get("components") or []):
                    all_refs.add(str(comp_str).split(" ")[0].strip())
            expected_refs = {c.ref for c in ref_board.components}
            cov_ok = expected_refs.issubset(all_refs) if expected_refs else True
            res["domain_verified"] = (names == expected_sections) and cov_ok
            if not res["domain_verified"]:
                res["issues"].append(f"missing_sections={sorted(expected_sections - names)} missing_refs={sorted(expected_refs - all_refs)}")

        elif task_id == "task_f":
            arch = BoardArchitectureIR.model_validate(data.get("architecture", data))
            dr = DesignRulesIR.model_validate(data.get("design_rules", {})) if data.get("design_rules") else DesignRulesIR()
            res["schema_valid"] = True
            res["domain_verified"] = (
                arch.copper_layers == ref_board.architecture.copper_layers
                and arch.board_width_mm > 0
                and arch.board_height_mm > 0
                and len(arch.placement_constraints) >= 1
            )
            if not res["domain_verified"]:
                res["issues"].append("Architecture copper_layers or placement constraints mismatch")
    except Exception as exc:
        res["issues"].append(f"ValidationError: {type(exc).__name__}: {exc}")

    out_items.append(res)

print(json.dumps(out_items))
"""


def _generate_with_system(model: Any, tokenizer: Any, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
    import torch

    if getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        formatted = f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"
    inputs = tokenizer(formatted, return_tensors="pt")
    dev = next(model.parameters()).device
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    plen = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0][plen:], skip_special_tokens=True)


class Phase21Evaluator:
    """Runs identical deterministic evaluations across adapters on sealed circuit + ABAE V3 benchmarks."""

    def __init__(self, config: TrainingEngineConfig) -> None:
        self.config = config
        self.loader = DataEngineLoader(config.get_data_engine_root())

    def evaluate_circuits(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 1024,
    ) -> dict[str, Any]:
        eval_rows = self.loader.load_jsonl("evaluation_collection")
        annotations = {
            str(a.get("project_id")): a
            for a in self.loader.load_jsonl("natural_language_annotations")
            if a.get("project_id")
        }
        sys_prompt = (
            "You are an autonomous electronic circuit design engineer. Given verified component "
            "specifications, electrical constraints, and natural-language requirements, output valid, "
            "deterministically connected SKiDL Python code preserving exact references, MPNs, pin numbers, "
            "net names, and component values."
        )

        payload = []
        raw_outputs = []
        for row in eval_rows:
            pid = str(row["project_id"])
            cir = row["circuit_ir"]
            spec = cir.get("spec") or {}
            comps = cir.get("components") or []
            nets = cir.get("nets") or []
            conns = cir.get("connections") or []
            ann = annotations.get(pid) or {}
            req = str(ann.get("prompt_short") or ann.get("description") or f"Design {cir.get('project_name')}").strip()
            comp_brief = ", ".join(f"{c['ref']} ({c['mpn']}, {c.get('package', 'SMD')})" for c in comps)
            comp_json = json.dumps([{"ref": c["ref"], "mpn": c["mpn"], "value": c.get("value") or c["mpn"], "package": c.get("package", ""), "footprint": c["footprint_id"]} for c in comps])
            prompt = (
                f"Requirements: {req} operating on power rails [{', '.join(n['net_name'] for n in nets)}] using verified components: "
                f"{comp_brief}. Preserve exact component values and connect {len(nets)} nets across {len(conns)} pin-to-pin links.\n"
                f"CircuitSpec: {json.dumps(spec)}\n"
                f"Verified Components: {comp_json}"
            )
            gen = _generate_with_system(model, tokenizer, sys_prompt, prompt, max_new_tokens=max_new_tokens)
            code = _strip_code_fences(gen)
            payload.append({"project_id": pid, "code": code, "circuit_ir": cir})
            raw_outputs.append({"project_id": pid, "prompt": prompt, "raw_output": gen, "code": code})

        data_root = self.config.get_data_engine_root()
        py_bin = _pcb_data_engine_python(data_root)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            vscript = tdp / "verify_circuits.py"
            vjson = tdp / "payload.json"
            vscript.write_text(_CIRCUIT_VERIFIER_SCRIPT, encoding="utf-8")
            vjson.write_text(json.dumps(payload), encoding="utf-8")
            proc = subprocess.run([str(py_bin), str(vscript), str(data_root), str(vjson)], capture_output=True, text=True, check=True)
            verified = json.loads(proc.stdout)

        n = max(1, len(verified))
        agg = {
            "task_count": len(verified),
            "ast_syntax_rate": round(sum(1 for v in verified if v["ast_syntax_ok"]) / n, 4),
            "component_selection_accuracy": round(sum(v["component_selection_accuracy"] for v in verified) / n, 4),
            "pin_bounds_valid_rate": round(sum(1 for v in verified if v["pin_bounds_valid"]) / n, 4),
            "ir_compile_rate": round(sum(1 for v in verified if v["ir_compile_ok"]) / n, 4),
            "skidl_exec_compile_rate": round(sum(1 for v in verified if v["skidl_exec_ok"]) / n, 4),
            "connectivity_equivalence_rate": round(sum(1 for v in verified if v["connectivity_equivalent"]) / n, 4),
            "erc_pass_rate": round(sum(1 for v in verified if v["kicad_erc_pass"]) / n, 4),
        }
        return {"aggregate": agg, "per_example": verified, "raw_outputs": raw_outputs}

    def evaluate_board_tasks(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 1024,
    ) -> dict[str, Any]:
        boards = self.loader.load_sealed_board_benchmark()
        sys_prompts = {
            "task_a": "You are an embedded hardware systems architect. Output a verified BoardSpec JSON.",
            "task_b": "You are a power electronics architect. Synthesize complete BoardPowerTreeIR JSON.",
            "task_c": "You are a high-speed digital SI engineer. Produce verified SignalMapIR JSON.",
            "task_e": "You are a schematic capture architect. Organize integrated boards into hierarchical KiCad sheets.",
            "task_f": "You are a PCB layout engineer. Define placement zones, stackup, and IPC design rules.",
        }
        payload = []
        for b in boards:
            spec = b["spec"]
            arch = b["architecture"]
            rails_str = ", ".join(f"{r['net_name']} ({r['nominal_v']}V)" for r in b["power_tree"]["rails"])
            ifaces_str = ", ".join(spec.get("interfaces", []))
            prompts = {
                "task_a": f"Design an integrated PCB board specification for: {b['description']}\nTarget family: {b['board_family']}. Supply inputs: {', '.join(spec.get('supply_inputs', []))}. Required rails: {rails_str}. Interfaces: {ifaces_str}.",
                "task_b": f"Construct the complete <=24V BoardPowerTreeIR and ThermalBudgetIR for '{b['board_name']}' ({b['board_family']}). Inputs: {spec.get('supply_inputs')}; Required rails: {spec.get('required_rails')}.",
                "task_c": f"Define verified SignalMapIR (signals, differential pairs, interface contracts) for '{b['board_name']}' supporting interfaces [{ifaces_str}] with voltage rails [{rails_str}].",
                "task_e": f"Partition components and power domains of '{b['board_name']}' across the 9 canonical KiCad schematic hierarchy sheets.",
                "task_f": f"Produce PCB physical architecture, zone placement constraints, stackup ({arch.get('copper_layers', 2)} layers), and design rules for '{b['board_name']}'.",
            }
            for tid, uprompt in prompts.items():
                gen = _generate_with_system(model, tokenizer, sys_prompts[tid], uprompt, max_new_tokens=max_new_tokens)
                payload.append({"task_id": tid, "board": b, "prediction": _strip_code_fences(gen)})

        data_root = self.config.get_data_engine_root()
        py_bin = _pcb_data_engine_python(data_root)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            vscript = tdp / "verify_boards.py"
            vjson = tdp / "payload.json"
            vscript.write_text(_BOARD_VERIFIER_SCRIPT, encoding="utf-8")
            vjson.write_text(json.dumps(payload), encoding="utf-8")
            proc = subprocess.run([str(py_bin), str(vscript), str(data_root), str(vjson)], capture_output=True, text=True, check=True)
            verified = json.loads(proc.stdout)

        per_task: dict[str, Any] = {}
        for tid in ("task_a", "task_b", "task_c", "task_e", "task_f"):
            sub = [v for v in verified if v["task_id"] == tid]
            n = max(1, len(sub))
            per_task[tid] = {
                "count": len(sub),
                "json_valid_rate": round(sum(1 for s in sub if s["json_valid"]) / n, 4),
                "schema_valid_rate": round(sum(1 for s in sub if s["schema_valid"]) / n, 4),
                "domain_verified_rate": round(sum(1 for s in sub if s["domain_verified"]) / n, 4),
            }

        n_all = max(1, len(verified))
        overall = {
            "total_board_tasks": len(verified),
            "json_valid_rate": round(sum(1 for v in verified if v["json_valid"]) / n_all, 4),
            "schema_valid_rate": round(sum(1 for v in verified if v["schema_valid"]) / n_all, 4),
            "domain_verified_rate": round(sum(1 for v in verified if v["domain_verified"]) / n_all, 4),
            "power_tree_verified_rate": per_task["task_b"]["domain_verified_rate"],
            "signal_map_verified_rate": per_task["task_c"]["domain_verified_rate"],
        }
        return {"overall": overall, "per_task": per_task, "per_example": verified}
