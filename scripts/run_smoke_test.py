"""Run minimal training smoke test."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["smoke-test", *sys.argv[1:]])
