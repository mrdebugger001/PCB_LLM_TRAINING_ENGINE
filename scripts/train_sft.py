"""Run QLoRA supervised fine-tuning."""
from src.cli.main import app
import sys

if __name__ == "__main__":
    app(["train", "sft", *sys.argv[1:]])
