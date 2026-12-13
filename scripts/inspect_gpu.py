"""Inspect GPU, CUDA, RAM, and VRAM compatibility."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["hardware", "inspect", *sys.argv[1:]])
