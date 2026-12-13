"""Export packaged adapter release."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["export-adapter", *sys.argv[1:]])
