"""Import the reviewed, byte-pinned Kaggle notebook for Windows multiprocessing."""

import hashlib
import json
from pathlib import Path
import sys


_directory = Path(__file__).resolve().parent
sys.path.insert(0, str(_directory / "packages"))
_notebook = _directory / "official_v20.ipynb"
_digest = "62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703"
_data = _notebook.read_bytes()
if hashlib.sha256(_data).hexdigest() != _digest:
    raise ValueError(f"Kaggle evaluator checksum mismatch: {_notebook}")
_code = "\n\n".join(
    "".join(cell["source"])
    for cell in json.loads(_data)["cells"] if cell["cell_type"] == "code"
)
exec(compile(_code, str(_notebook), "exec"), globals())
