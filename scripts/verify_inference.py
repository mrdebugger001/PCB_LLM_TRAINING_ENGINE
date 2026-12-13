"""Verify local inference with base model and adapter."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["inference-test", *sys.argv[1:]])
