"""Inspect downloaded model format and architecture."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["model", "inspect", *sys.argv[1:]])
