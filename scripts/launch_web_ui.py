"""Single-command launcher for the trained DeepSeek LoRA model + ChatGPT/Antigravity Web UI."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Start PCB Design AI Web UI & Trained DeepSeek LoRA Model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"Starting PCB Design AI Studio Web UI at {url} ...", flush=True)
    print("Loading DeepSeek-R1-0528-Qwen3-8B (4-bit) + PCB LoRA adapter in background (~20-40s)...", flush=True)

    from src.web_ui.server import run_server

    server = run_server(host=args.host, port=args.port, load_in_bg=True)
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    print(f"Web UI live at {url} (Press Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down PCB Design AI Studio...", flush=True)
        server.shutdown()


if __name__ == "__main__":
    main()
