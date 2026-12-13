"""Tests for WebUiState file explorer, path sandboxing, and KiCad compiler integration."""

from __future__ import annotations

from pathlib import Path

from src.web_ui.server import WebUiState


def test_web_ui_state_paths_and_compilation(temp_training_env):
    state = WebUiState(temp_training_env)
    assert state.status == "loading"
    assert (Path(state.config.root_dir) / "outputs").exists()

    # Path traversal outside outputs/ and compiled_kicad/ must be blocked
    assert state.is_allowed_path(Path("C:/Windows/System32/cmd.exe")) is False
    assert state.is_allowed_path(state.outputs_dir / ".." / "configs" / "model.yaml") is False

    # Valid SKiDL inside outputs_dir is allowed and compiles to KiCad
    sample_skidl = state.outputs_dir / "test_rc_filter.py"
    sample_skidl.write_text(
        'from skidl import Part, Net, generate_netlist\n'
        'def build_circuit():\n'
        '    n1, n2, n3 = Net("VIN"), Net("VOUT"), Net("GND")\n'
        '    r1 = Part("Device", "R", ref="R1", value="10k", footprint="Resistor_SMD:R_0603_1608Metric")\n'
        '    c1 = Part("Device", "C", ref="C1", value="100nF", footprint="Capacitor_SMD:C_0603_1608Metric")\n'
        '    n1 += r1[1]\n'
        '    n2 += r1[2], c1[1]\n'
        '    n3 += c1[2]\n',
        encoding="utf-8",
    )
    assert state.is_allowed_path(sample_skidl) is True

    compile_res = state.compile_to_kicad(sample_skidl)
    assert compile_res["ok"] is True
    assert Path(compile_res["result"]["kicad_sch"]).exists()
    assert Path(compile_res["result"]["netlist_file"]).exists()
    assert Path(compile_res["result"]["kicad_pcb"]).exists()
    assert Path(compile_res["result"]["sch_svg"]).exists()
    assert Path(compile_res["result"]["pcb_svg"]).exists()
    assert compile_res["result"]["erc"]["status"] == "PASS"

    files_listing = state.list_files()
    assert any(item["name"] == "test_rc_filter.py" for item in files_listing["skidl_outputs"])
    assert any(proj["name"] == "test_rc_filter" for proj in files_listing["compiled_projects"])
