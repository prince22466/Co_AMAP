"""Stage and score the pinned QUICK_20 run within its Colab allocation."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from fetch_quick20_archive import ArchiveReader, select_members


HERE = Path(__file__).resolve().parent
COLAB = Path.home() / ".local/bin/colab.exe"
COMPETITION = "gemma-4-developer-agent"
SEED = HERE.parent / "wsp_31"
STAGED = HERE / "evals/verification_harness/kaggle_original_examples_quick20_r1"
PAYLOAD = HERE / "evals/colab_native_verification_inputs/verification-inputs.bin"
TASK_INDEX = HERE.parents[3] / "competition_material/competition_data/tasks.jsonl"

BOOTSTRAP = '''
import runpy
import subprocess
import sys
from pathlib import Path

root = Path('/content/wsp')
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], check=True)
runtime = {
    'swegemma': '0.2.11', 'adk-submission': '0.2.13', 'adk-eval-core': '0.1.0',
    'google-adk': '1.36.1', 'vllm': '0.19.1', 'litellm': '1.82.4', 'torch': '2.10.0+cu128',
}
if (root / 'archive.json').is_file():
    fetch = ['fetch_quick20_archive.py', 'archive.json', 'input/competitions/gemma-4-developer-agent']
else:
    fetch = ['fetch_public_data.py']
with (root / 'snapshot_staging.log').open('w') as log:
    snapshots = subprocess.Popen([sys.executable, '-u', *fetch], stdout=log, stderr=log)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kagglehub'], check=True)
runpy.run_path('prepare_colab.py')
pins = [f'{package}=={runtime[package]}' for package in ('google-adk', 'litellm')]
setup = runpy.run_path('prepare_evaluator.py', init_globals={'runtime_pins': pins})['proc']
if setup.wait() != 0:
    raise RuntimeError('Evaluator environment setup failed. See env_setup.log.')
if snapshots.wait() != 0:
    raise RuntimeError('Competition inputs failed to stage. See snapshot_staging.log.')
python = root / 'eval_env/bin/python'
probe = ('from importlib.metadata import version; expected = ' + repr(runtime)
         + '; actual = {name: version(name) for name in expected}; '
         + 'assert actual == expected, actual; print("Frozen runtime versions verified", flush=True)')
subprocess.run([str(python), '-c', probe], check=True)
subprocess.run([str(python), '-u', 'run_native_verification_colab.py', 'verification-harness.ipynb',
                'staging.json', '--payload', 'verification-inputs.bin', '--workers', '2',
                '--output', '/content/wsp/quick20-score'], check=True)
'''

START = '''
import subprocess
import sys
import zipfile
from pathlib import Path

bundle = Path('/content/quick20-inputs.zip')
root = Path('/content/wsp')
root.mkdir(exist_ok=True)
with zipfile.ZipFile(bundle) as archive:
    archive.extractall(root)
bundle.unlink()
with (root / 'quick20.log').open('w') as log:
    proc = subprocess.Popen(['bash', '-c', f'{sys.executable} -u quick20_bootstrap.py; echo $? > quick20.exit'],
                            cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print('BOOTSTRAP_PID=' + str(proc.pid), flush=True)
'''

STATUS = '''
import json
from pathlib import Path

root = Path('/content/wsp')
def last_line(path):
    return next(iter(reversed(path.read_text(errors='replace').splitlines())), '') if path.is_file() else ''
print('QUICK20_STATUS=' + json.dumps({
    'exit': last_line(root / 'quick20.exit'),
    'bootstrap': last_line(root / 'quick20.log'),
    'workers': {path.parent.name: last_line(path) for path in root.glob('quick20-score/worker-*/worker.log')},
}))
'''

ARCHIVE = '''
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root = Path('/content/wsp')
with ZipFile('/content/quick20-results.zip', 'w', compression=ZIP_DEFLATED) as archive:
    for path in [*root.glob('*.log'), *root.glob('*.exit'), *root.glob('quick20-score/**/*')]:
        if path.is_file() and 'sample_submission' not in path.relative_to(root).parts:
            archive.write(path, path.relative_to(root))
print('ARCHIVED')
'''


class AssignmentUnavailable(RuntimeError):
    """Colab declined the GPU request without creating a runtime."""


def colab(*args, code=None, timeout=60):
    result = subprocess.run(
        [str(COLAB), *args], input=code, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout,
    )
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
    return result.stdout


def signed_inputs(task_ids):
    from kaggle.api.kaggle_api_extended import ApiDownloadDataFileRequest, KaggleApi

    api = KaggleApi()
    api.authenticate()
    filenames = [f"snapshots/{issue}.tgz" for issue in task_ids]
    token = None
    while True:
        page = api.competition_list_files(COMPETITION, page_token=token, page_size=200)
        filenames.extend(info.name for info in page.files if info.name.startswith("wheels/") and info.name.endswith(".whl"))
        token = page.next_page_token
        if not token:
            break
    if not any(path.startswith("wheels/") for path in filenames):
        raise ValueError("The published competition wheel list is empty")

    def resolve(name):
        for attempt in range(3):
            try:
                with api.build_kaggle_client() as client:
                    request = ApiDownloadDataFileRequest()
                    request.competition_name = COMPETITION
                    request.file_name = name
                    response = client.competitions.competition_api_client.download_data_file(request)
                    try:
                        url = response.request.url
                    finally:
                        response.close()
                origin = urlparse(url)
                if origin.scheme != "https" or origin.hostname != "storage.googleapis.com" or not origin.query:
                    raise ValueError("Expected a file-scoped storage URL")
                return name, url
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status == 429:
                    retry_after = exc.response.headers.get("Retry-After", "")
                    retry_hint = f"; retry after {retry_after} seconds" if retry_after.isdecimal() else ""
                    if retry_after.isdecimal() and int(retry_after) <= 120 and attempt < 2:
                        print(f"Kaggle asked for a {retry_after}-second pause. Retaining resolved inputs.", flush=True)
                        time.sleep(int(retry_after) + 1)
                        continue
                    raise RuntimeError(f"Kaggle rate-limited the download for {name}{retry_hint}") from None
                if attempt == 2:
                    reason = f"HTTP {status}" if status is not None else type(exc).__name__
                    raise RuntimeError(f"Could not stage {name} ({reason})") from None
                time.sleep(2 * (attempt + 1))

    links = {}
    for name in filenames:
        if links:
            time.sleep(1.1)
        filename, url = resolve(name)
        links[filename] = url
        if len(links) % 25 == 0:
            print(f"Resolved {len(links)}/{len(filenames)} competition inputs", flush=True)
    return links


def archive_inputs(task_ids):
    from kaggle.api.kaggle_api_extended import ApiDownloadDataFilesRequest, KaggleApi

    api = KaggleApi()
    api.authenticate()
    try:
        with api.build_kaggle_client() as client:
            request = ApiDownloadDataFilesRequest()
            request.competition_name = COMPETITION
            with client.competitions.competition_api_client.download_data_files(request) as response:
                url = response.request.url
                size = int(response.headers["Content-Length"])
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        reason = f"HTTP {status}" if status is not None else type(exc).__name__
        raise RuntimeError(f"Could not open the published competition archive ({reason})") from None
    with ArchiveReader(url, size) as reader, zipfile.ZipFile(reader) as archive:
        files = select_members(archive, task_ids)
        print(f"Verified {len(files)} published competition inputs in the archive index "
              f"({sum(member.file_size for member in files) / 1e9:.2f} GB).", flush=True)
    return {"url": url, "size": size, "task_ids": list(task_ids)}


def run(session, bundle, output, *, gpu="L4"):
    usage = colab("usage")
    if not re.search(r"Active assignments:\s*0\b", usage):
        raise RuntimeError("The Colab account already has an active assignment")
    balance = float(re.search(r"Current balance:\s*([\d.]+)", usage)[1])
    budget = min(balance, 2.0)
    if budget <= 0:
        raise RuntimeError("No Colab compute units are available")
    started = time.monotonic()
    assigned = False
    bootstrap_sent = False
    try:
        try:
            print(colab("new", "-s", session, "--gpu", gpu, timeout=100), flush=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            diagnostic = "\n".join(
                part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part or ""
                for part in (exc.stdout, exc.stderr)
            )
            reasons = ("Service Unavailable", "Too Many Requests", "Unauthorized", "Forbidden")
            reason = next((message for message in reasons if message in diagnostic), type(exc).__name__)
            print(f"Colab assignment failed: {reason}", flush=True)
            sessions = colab("sessions")
            assigned = f"[{session}]" in sessions
            if reason == "Service Unavailable" and "No active sessions found" in sessions:
                raise AssignmentUnavailable(f"Colab did not create a {gpu} runtime") from None
            raise RuntimeError(f"Colab did not confirm the requested {gpu} assignment") from None
        assigned = True
        usage = colab("usage")
        rate = float(re.search(r"Usage rate:\s*([\d.]+)", usage)[1])
        if rate <= 0:
            raise RuntimeError("Colab did not report a positive GPU usage rate")
        deadline = started + budget * 3600 / rate
        print(f"{gpu} allocated at {rate:.2f} units/hour. Hard budget is {budget:.2f} units.", flush=True)
        colab("upload", "-s", session, str(bundle), "/content/quick20-inputs.zip", timeout=160)
        print(colab("exec", "-s", session, "--timeout", "45", code=START), flush=True)
        bootstrap_sent = True
        # Reserve time for collecting the graded rows and releasing the assignment.
        score_deadline = deadline - 180
        while time.monotonic() < score_deadline:
            try:
                text = colab("exec", "-s", session, "--timeout", "20", code=STATUS, timeout=40)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                time.sleep(8)
                continue
            lines = [line for line in text.splitlines() if line.startswith("QUICK20_STATUS=")]
            if lines:
                status = json.loads(lines[-1].removeprefix("QUICK20_STATUS="))
                print(json.dumps(status), flush=True)
                if status["exit"]:
                    if status["exit"] != "0":
                        raise RuntimeError("Colab evaluation failed. Collecting logs before releasing the runtime.")
                    return
            time.sleep(min(35, max(0, score_deadline - time.monotonic())))
        raise TimeoutError("Reached the scoring deadline within the compute budget")
    finally:
        try:
            if bootstrap_sent:
                colab("exec", "-s", session, "--timeout", "45", code=ARCHIVE, timeout=55)
                colab("download", "-s", session, "/content/quick20-results.zip", str(output), timeout=55)
        finally:
            if assigned:
                print(colab("stop", "-s", session, timeout=30), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="wsp39quick20")
    parser.add_argument("--gpu", choices=("L4", "G4"), default="L4")
    parser.add_argument("--fallback-session", help="Retry once after a confirmed assignment refusal, reusing the input bundle")
    parser.add_argument("--per-file", action="store_true", help="Stage via individual links if archive ranges are unavailable")
    parser.add_argument("--output", type=Path, default=STAGED / "colab-quick20-results.zip")
    parser.add_argument("--preflight", action="store_true", help="Resolve the frozen inputs without starting Colab")
    args = parser.parse_args()
    receipt = json.loads((STAGED / "staging.json").read_bytes())
    if hashlib.sha256(PAYLOAD.read_bytes()).hexdigest() != receipt["payload_sha256"]:
        raise ValueError("Verification payload does not match the staging receipt")
    cohort = json.loads((STAGED / "quick20_cohort.json").read_bytes())
    if hashlib.sha256(TASK_INDEX.read_bytes()).hexdigest() != cohort["task_index_sha256"]:
        raise ValueError("The local competition index does not match the frozen QUICK_20 cohort")
    if list(receipt["quick20_snapshots"]) != cohort["ordered_task_ids"]:
        raise ValueError("The staging receipt does not match the ordered QUICK_20 cohort")
    if args.per_file:
        plan_name = "objects.json"
        plan = signed_inputs(receipt["quick20_snapshots"])
        print(f"Resolved {len(plan)} file-scoped competition inputs", flush=True)
    else:
        plan_name = "archive.json"
        plan = archive_inputs(receipt["quick20_snapshots"])
    if args.preflight:
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / "quick20-inputs.zip"
        with zipfile.ZipFile(bundle, "x") as archive:
            for path in (
                HERE / "run_native_verification_colab.py", HERE / "fetch_quick20_archive.py",
                STAGED / "verification-harness.ipynb", STAGED / "staging.json",
                PAYLOAD, *(SEED / name for name in ("fetch_public_data.py", "prepare_colab.py", "prepare_evaluator.py")),
            ):
                archive.write(path, path.name)
            archive.write(TASK_INDEX, f"input/competitions/{COMPETITION}/tasks.jsonl")
            archive.writestr(plan_name, json.dumps(plan))
            archive.writestr("quick20_bootstrap.py", BOOTSTRAP)
        try:
            run(args.session, bundle, args.output.resolve(), gpu=args.gpu)
        except AssignmentUnavailable:
            if not args.fallback_session:
                raise
            run(args.fallback_session, bundle, args.output.resolve(), gpu=args.gpu)


if __name__ == "__main__":
    main()
