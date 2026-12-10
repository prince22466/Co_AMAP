"""Import the reviewed and byte-pinned Kaggle scoring notebook."""

import hashlib
import json
from pathlib import Path


METRIC_VERSION = 20


_directory = Path(__file__).resolve().parent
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
