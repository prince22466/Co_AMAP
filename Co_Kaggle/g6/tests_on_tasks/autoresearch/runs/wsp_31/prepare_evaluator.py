"""Install the competition's public vLLM and evaluator wheels in an isolated Colab environment."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def probe_task_venv(python):
    with tempfile.TemporaryDirectory(prefix="wsp-task-venv-") as temporary:
        target = Path(temporary) / "venv"
        result = subprocess.run([str(python), "-m", "venv", str(target)], capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            subprocess.run([str(target / "bin/python"), "-m", "pip", "--version"], check=True, timeout=30)
        return result


def prepare_task_python(python):
    result = probe_task_venv(python)
    if result.returncode == 0:
        return
    if "ensurepip" not in (result.stdout + result.stderr).lower():
        raise RuntimeError(result.stderr or result.stdout)
    package = ["apt-get", "install", "-y", "--no-install-recommends", "python3.12-venv"]
    if subprocess.run(package, timeout=210).returncode:
        subprocess.run(["apt-get", "update"], check=True, timeout=210)
        subprocess.run(package, check=True, timeout=210)
    result = probe_task_venv(python)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)


root = Path("/content/wsp")
assets = json.loads((root / "assets.json").read_text())
uv = shutil.which("uv")
if uv is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv = shutil.which("uv")
venv = root / "eval_env"
subprocess.run([uv, "venv", "--python", "3.12", "--seed", "--allow-existing", str(venv)], check=True)
prepare_task_python(venv / "bin/python")
print("Task virtual environment preflight passed", flush=True)
wheels = root / "eval_wheels"
wheels.mkdir(exist_ok=True)
for wheel in Path(assets["wheels"]).glob("*.whl"):
    name = wheel.name
    if "cu128" in name and "+cu128" not in name:
        name = name.replace("cu128", "+cu128")
    if not (wheels / name).exists():
        (wheels / name).symlink_to(wheel)
print(sorted(p.name for p in wheels.iterdir()), flush=True)
packages = ("adk_eval_core-", "adk_submission-", "swegemma-", "vllm-", "transformers-", "compressed_tensors-")
required = [str(p) for p in sorted(wheels.iterdir()) if p.name.startswith(packages)]
assert len(required) == len(packages)
env = dict(os.environ, UV_INDEX_STRATEGY="unsafe-best-match", UV_HTTP_TIMEOUT="120")
cmd = [uv, "pip", "install", "--python", str(venv / "bin/python"), "--find-links", str(wheels),
       "--extra-index-url", "https://download.pytorch.org/whl/cu128",
       "torch==2.10.0+cu128", "torchaudio==2.10.0+cu128", "torchvision==0.25.0+cu128",
       "ipython", "pandas", "pytest", *required, *globals().get("runtime_pins", ())]
with (root / "env_setup.log").open("w") as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
print("Evaluator environment setup PID", proc.pid, flush=True)
