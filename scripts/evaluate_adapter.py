"""Evaluate base vs fine-tuned adapter."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["evaluate", *sys.argv[1:]])
