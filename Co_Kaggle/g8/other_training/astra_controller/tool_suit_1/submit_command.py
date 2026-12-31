"""Model-facing tool_suit_1 entrypoint for the canonical submit_command implementation."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    environment = Path(__file__).resolve().parents[1] / "environment"
    sys.path.insert(0, str(environment))
    runpy.run_path(str(environment / "submit_command.py"), run_name="__main__")
