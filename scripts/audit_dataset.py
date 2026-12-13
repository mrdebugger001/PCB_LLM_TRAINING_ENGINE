"""Run training readiness audit against PCB_DATA_ENGINE."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["dataset", "audit", *sys.argv[1:]])
