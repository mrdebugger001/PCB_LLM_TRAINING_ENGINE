"""Run original model baseline evaluation."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["baseline", "run", *sys.argv[1:]])
