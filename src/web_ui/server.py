"""Local ChatGPT/Antigravity-style Web UI server for PCB_LLM_TRAINING_ENGINE."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.config import TrainingEngineConfig
from src.inference.tester import AdapterInferenceTester


class WebUiState:
    """Holds shared loaded model, paths, and synchronization lock."""

    def __init__(self, config: TrainingEngineConfig, adapter_rel: str = "adapters/PCB_LLM_RELEASE_v1/model/adapter") -> None:
        self.config = config
        self.model_path = str(config.load_yaml("model.yaml")["model_path"])
        self.adapter_path = (config.root_dir / adapter_rel).resolve()
        self.outputs_dir = (config.root_dir / "outputs").resolve()
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.data_engine_root = config.get_data_engine_root().resolve()
        self.compiled_dir = (self.data_engine_root / "data" / "artifacts" / "compiled_kicad").resolve()
        self.compiled_dir.mkdir(parents=True, exist_ok=True)

        self.status = "loading"
        self.error: str | None = None
        self.tester = AdapterInferenceTester()
        self.model: Any = None
        self.tokenizer: Any = None
        self.lock = threading.Lock()

    def load_model_sync(self) -> None:
        try:
            self.status = "loading"
            mdl, tok = self.tester.load_model_and_adapter(self.model_path, self.adapter_path)
            self.model = mdl
            self.tokenizer = tok
            self.status = "ready"
        except Exception as exc:
            self.status = "error"
            self.error = str(exc)

    def start_background_load(self) -> threading.Thread:
        t = threading.Thread(target=self.load_model_sync, daemon=True)
        t.start()
        return t

    def is_allowed_path(self, target: Path) -> bool:
        resolved = target.resolve()
        for base in (self.outputs_dir, self.compiled_dir):
            try:
                resolved.relative_to(base)
                return True
            except ValueError:
                continue
        return False

    def list_files(self) -> dict[str, Any]:
        skidl_outputs = [
            {"name": p.name, "path": str(p.resolve()), "size_bytes": p.stat().st_size}
            for p in sorted(self.outputs_dir.glob("*.py"), key=lambda x: x.stat().st_mtime, reverse=True)
        ]
        compiled_projects: list[dict[str, Any]] = []
        if self.compiled_dir.exists():
            dirs = [d for d in self.compiled_dir.iterdir() if d.is_dir()]
            dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            for d in dirs:
                files = [str(f.resolve()) for f in sorted(d.iterdir()) if f.is_file()]
                compiled_projects.append({"name": d.name, "dir": str(d.resolve()), "files": files})
        return {"skidl_outputs": skidl_outputs, "compiled_projects": compiled_projects}

    def generate_skidl(self, prompt: str, max_new_tokens: int = 512) -> dict[str, Any]:
        if self.status != "ready" or self.model is None:
            return {"ok": False, "error": f"Model is not ready (status={self.status})."}
        with self.lock:
            text = self.tester.generate(self.model, self.tokenizer, prompt, max_new_tokens=max_new_tokens)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_file = self.outputs_dir / f"circuit_{stamp}.py"
        out_file.write_text(text, encoding="utf-8")
        return {"ok": True, "output": text, "skidl_file": str(out_file.resolve())}

    def compile_to_kicad(self, skidl_file: Path) -> dict[str, Any]:
        resolved = skidl_file.resolve()
        if not self.is_allowed_path(resolved) or not resolved.exists():
            return {"ok": False, "error": f"Invalid or unauthorized SKiDL path: {skidl_file}"}

        py_exe = self.data_engine_root / ".venv" / "Scripts" / "python.exe"
        compiler_script = self.data_engine_root / "scripts" / "compile_skidl_to_kicad.py"
        if not py_exe.exists() or not compiler_script.exists():
            return {"ok": False, "error": "PCB_DATA_ENGINE compiler environment not found."}

        out_dir = self.compiled_dir / resolved.stem
        proc = subprocess.run(
            [str(py_exe), str(compiler_script), str(resolved), "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stdout + "\n" + proc.stderr).strip()
            return {"ok": False, "error": err_msg}

        # Extract JSON summary printed at the end of stdout
        import re

        stdout = proc.stdout.strip()
        match = re.search(r'\{\s*"skidl_file":', stdout)
        if not match:
            return {"ok": False, "error": f"Compiler produced no JSON summary:\n{stdout}"}
        try:
            result = json.loads(stdout[match.start():])
            return {"ok": True, "result": result}
        except json.JSONDecodeError:
            return {"ok": False, "error": stdout}


def make_handler(state: WebUiState) -> type[BaseHTTPRequestHandler]:
    html_bytes = (Path(__file__).resolve().parent / "static" / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif self.path == "/api/status":
                self._send_json({
                    "status": state.status,
                    "error": state.error,
                    "model_path": state.model_path,
                    "adapter_path": str(state.adapter_path),
                    "outputs_dir": str(state.outputs_dir),
                    "compiled_dir": str(state.compiled_dir),
                })
            elif self.path == "/api/files":
                self._send_json(state.list_files())
            elif self.path.startswith("/api/svg"):
                qs = parse_qs(urlparse(self.path).query)
                raw_p = (qs.get("path") or [""])[0]
                target = Path(raw_p).resolve()
                if not state.is_allowed_path(target) or target.suffix.lower() != ".svg" or not target.is_file():
                    self._send_json({"error": "Invalid SVG path"}, code=403)
                    return
                svg_bytes = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(svg_bytes)))
                self.end_headers()
                self.wfile.write(svg_bytes)
            else:
                self._send_json({"error": "Not found"}, code=404)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, code=400)
                return

            if self.path == "/api/generate":
                prompt = str(body.get("prompt", "")).strip()
                max_tok = int(body.get("max_new_tokens", 512))
                res = state.generate_skidl(prompt, max_new_tokens=max_tok)
                self._send_json(res, code=200 if res["ok"] else 503)

            elif self.path == "/api/compile":
                skidl_path = Path(str(body.get("skidl_file", "")))
                res = state.compile_to_kicad(skidl_path)
                self._send_json(res)

            elif self.path == "/api/read-file":
                target = Path(str(body.get("path", ""))).resolve()
                if not state.is_allowed_path(target) or not target.is_file():
                    self._send_json({"error": "Access denied or file not found"}, code=403)
                    return
                self._send_json({"content": target.read_text(encoding="utf-8", errors="replace")})

            elif self.path == "/api/save-file":
                target = Path(str(body.get("path", ""))).resolve()
                content = str(body.get("content", ""))
                if not state.is_allowed_path(target) or target.suffix.lower() != ".py":
                    self._send_json({"ok": False, "error": "Only .py files inside outputs/ may be edited"}, code=403)
                    return
                target.write_text(content, encoding="utf-8")
                self._send_json({"ok": True, "path": str(target)})

            elif self.path == "/api/open-folder":
                target = Path(str(body.get("path", ""))).resolve()
                if not state.is_allowed_path(target) or not target.exists():
                    self._send_json({"ok": False, "error": "Invalid path"}, code=403)
                    return
                if target.is_file():
                    subprocess.Popen(["explorer.exe", f"/select,{target}"])
                else:
                    subprocess.Popen(["explorer.exe", str(target)])
                self._send_json({"ok": True})

            else:
                self._send_json({"error": "Not found"}, code=404)

    return Handler


def run_server(host: str = "127.0.0.1", port: int = 8765, load_in_bg: bool = True) -> ThreadingHTTPServer:
    cfg = TrainingEngineConfig()
    state = WebUiState(cfg)
    if load_in_bg:
        state.start_background_load()
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server
