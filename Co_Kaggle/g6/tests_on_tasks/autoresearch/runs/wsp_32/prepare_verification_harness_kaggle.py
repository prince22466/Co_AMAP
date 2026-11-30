"""Stage the private offline Kaggle notebook for the same-adapter verifier A/B."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from build_v38_feedback_replays import HERE, digest, read_pinned
from remote_v31_dispatch_replays import CHAMPION_SHA
from replay_verification_harness import BUNDLE_SHA
from submission_verification import verify_protocol


DATASET = "prince22466/g6-formal-verification-inputs"
KERNEL = "prince22466/g6-formal-verification-harness"
WHEELHOUSE = "metric/gemma-4-developer-agent-wheelhouse"
MODEL = "google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"
PYTHON312_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
PAYLOAD = "verification-inputs.bin"
CASES = {"fastapi_14794", "requests_6589", "rich_3006"}
APPROVED_PAYLOAD_SHA = "0b0b9d6af54e5b7dde726afb658ed393cb7fea135558ec2c572d7fbf32dae231"
WSP = HERE.parents[1]
MODULES = (
    "remote_v45_repair_rollouts.py", "submission_verification.py", "remote_v31_dispatch_replays.py",
    "build_v38_feedback_replays.py", "build_v39_reread_replays.py", "audit_replay_failure_evidence.py",
    "event_funnel_analyzer.py", "decision_cases_v2.py", "build_v21_disjoint_corpus.py",
)
DEPENDENCIES = (
    "pytest==8.3.5", "pytest-httpbin==2.1.0", "httpbin==0.10.2", "Flask==2.2.5", "Werkzeug==2.3.8",
    "flasgger==0.9.7.1", "urllib3==2.3.0", "requests==2.32.5", "markdown-it-py==3.0.0", "pygments==2.20.0",
    "annotated-doc==0.0.4", "pydantic==2.12.5", "starlette==0.50.0", "httpx==0.28.1", "anyio==4.9.0",
)
BOOTSTRAP = """import sys
from pathlib import Path

import remote_v31_dispatch_replays as engine
import remote_v45_repair_rollouts as rollout

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    engine.ROOT = rollout.ROOT = root
    sys.argv = [__file__, "--verification-ab", "--inputs", str(root / "rollout_input"),
                "--adapters", str(root / "arm_adapters"), "--deps", str(root / "repair_deps"),
                "--output", "/kaggle/working/native_summary.json"]
    rollout.main()
"""


def notebook_cells(payload_sha, comparison=None, contracts=None):
    template = WSP / "kaggle_eval_kernel" / "gemma-4-developer-agent-testing_v12_wsp.ipynb"
    original = json.loads(template.read_bytes())
    setup, = ["".join(cell["source"]) for cell in original["cells"]
              if "Wheelhouse installation complete." in "".join(cell.get("source", []))]
    overlays = {}
    arms = ("baseline", "verification")
    if comparison:
        overlays = {name: (HERE / name).read_text(encoding="utf-8")
                    for name in ("remote_v45_repair_rollouts.py", "submission_verification.py")}
        mode, arms = comparison
        options = repr(mode)
        if contracts:
            overlays["behavioral_contracts.json"] = json.dumps(contracts, sort_keys=True)
            options += ', str(root / "behavioral_contracts.json")'
        overlays["run_formal.py"] = BOOTSTRAP.replace('"--verification-ab"', options)
        for name, source in overlays.items():
            if name.endswith(".py"):
                compile(source, name, "exec")
    run = f"""import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path('/tmp/g6-formal-verification')
root.mkdir(exist_ok=True)
mounts = [Path('/kaggle/input/datasets/{DATASET}'), Path('/kaggle/input/{DATASET.split('/')[1]}')]
payload = next((directory / '{PAYLOAD}' for directory in mounts if (directory / '{PAYLOAD}').is_file()), None)
if payload is None:
    matches = list(Path('/kaggle/input').rglob('{PAYLOAD}'))
    assert len(matches) == 1, matches
    payload = matches[0]
assert hashlib.sha256(payload.read_bytes()).hexdigest() == {payload_sha!r}
with zipfile.ZipFile(payload) as archive:
    archive.extractall(root)
for name, source in {overlays!r}.items():
    (root / name).write_text(source, encoding='utf-8')
fixture = root / 'rollout_inputs.zip'
assert hashlib.sha256(fixture.read_bytes()).hexdigest() == {BUNDLE_SHA!r}
with zipfile.ZipFile(fixture) as archive:
    archive.extractall(root / 'rollout_input')
model = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2')
assert (model / 'config.json').is_file(), model
wheels = Path('/tmp/wheelhouse')
(root / 'assets.json').write_text(json.dumps({{'model': str(model), 'wheels': str(wheels)}}))
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--ignore-installed',
                '--find-links', str(root / 'test_wheels'), '--target', str(root / 'repair_deps'),
                *{DEPENDENCIES!r}], check=True)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], check=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1')
subprocess.run([sys.executable, '-u', str(root / 'run_formal.py')], cwd=root, env=env, check=True)

raw = json.loads(Path('/kaggle/working/native_summary.json').read_bytes())
assert raw['adapter_sha256'] == {dict.fromkeys(arms, CHAMPION_SHA)!r}
assert raw['verification_protocol'] == {verify_protocol()!r}
outcome = {{}}
for arm, branch in raw['results'].items():
    assert {{row['issue'] for row in branch['episodes']}} == {CASES!r}
    outcome[arm] = {{}}
    for row in branch['episodes']:
        grade = row.get('submission_grade') or row.get('preservation_grade') or {{}}
        result = grade.get('details') or grade
        verdicts = [event['response']['verification']['verdict'] for event in row['events']
                    if event['response'] and 'verification' in event['response']]
        outcome[arm][row['issue']] = {{'outcome': row['outcome'], 'verification_verdicts': verdicts,
            'grader_passed': result.get('exit_code') == 0 and ' passed' in result.get('stdout', ''),
            'grader_exit_code': result.get('exit_code'), 'elapsed_seconds': row['elapsed_seconds']}}
Path('/kaggle/working/live_comparison.json').write_text(json.dumps(outcome, indent=2) + '\\n')
print(json.dumps(outcome, indent=2), flush=True)
"""
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": source.splitlines(keepends=True)} for source in (setup, run)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 4}


def stage(inputs, deps, directory):
    read_pinned(inputs, BUNDLE_SHA)
    dataset, kernel = directory / "dataset", directory / "kernel"
    dataset.mkdir(parents=True, exist_ok=True)
    kernel.mkdir(parents=True, exist_ok=True)
    champion = WSP.parents[1] / "submission_nb/artifacts/submission_40.zip"
    wheels = sorted(deps.glob("*.whl"))
    if not wheels or not any(path.name.startswith("pydantic_core-") and "cp312" in path.name for path in wheels):
        raise ValueError("Expected the pinned Linux Python 3.12 pytest wheel set")
    payload = dataset / PAYLOAD
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as packed, zipfile.ZipFile(champion) as archive:
        for name in MODULES:
            packed.write(HERE / name, name)
        weights = archive.read("adapters/wsp_r1/adapter_model.safetensors")
        if digest(weights) != CHAMPION_SHA:
            raise ValueError("The experiment requires the pinned champion")
        packed.writestr("arm_adapters/champion/adapter_model.safetensors", weights)
        packed.writestr("arm_adapters/champion/adapter_config.json", archive.read("adapters/wsp_r1/adapter_config.json"))
        packed.write(inputs, "rollout_inputs.zip")
        packed.writestr("run_formal.py", BOOTSTRAP)
        for wheel in wheels:
            packed.write(wheel, "test_wheels/" + wheel.name)
    with zipfile.ZipFile(payload) as packed:
        if packed.testzip() is not None:
            raise ValueError("The Kaggle input archive failed integrity validation")
    sha = digest(payload.read_bytes())
    compile(BOOTSTRAP, "run_formal.py", "exec")
    (dataset / "dataset-metadata.json").write_text(json.dumps(
        {"id": DATASET, "title": "G6 Formal Verification Inputs", "licenses": [{"name": "other"}]}, indent=2
    ) + "\n", encoding="utf-8")
    write_kernel(kernel, sha)
    return {"dataset": DATASET, "kernel": KERNEL, "payload_sha256": sha, "payload_bytes": payload.stat().st_size,
            "offline_wheels": len(wheels)}


def write_kernel(kernel, sha, *, comparison=None, contracts=None):
    notebook = notebook_cells(sha, comparison, contracts)
    for cell in notebook["cells"]:
        compile("".join(cell["source"]), "<kaggle-cell>", "exec")
    filename = "verification-harness.ipynb"
    (kernel / filename).write_text(json.dumps(notebook) + "\n", encoding="utf-8")
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "G6 Formal Verification Harness", "code_file": filename,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": False, "dataset_sources": [DATASET, WHEELHOUSE], "model_sources": [MODEL],
        "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [], "machine_shape": "NvidiaL4",
        "docker_image_pinning_type": "original", "docker_image": PYTHON312_IMAGE,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "deps"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--directory", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--grounded-retry", action="store_true", help="Stage source-grounded feedback with the approved inputs.")
    modes.add_argument("--edit-retry", action="store_true", help="Stage the clean-checkpoint edit comparison with the approved inputs.")
    modes.add_argument("--contract-retry", type=Path, metavar="PREFLIGHT",
                       help="Stage the verified issue-derived checks from the local preflight report.")
    args = parser.parse_args()
    if args.grounded_retry or args.edit_retry or args.contract_retry:
        payload = args.directory / "dataset" / PAYLOAD
        read_pinned(payload, APPROVED_PAYLOAD_SHA)
        contracts = None
        if args.contract_retry:
            report = json.loads(args.contract_retry.read_bytes())
            cases = report["cases"]
            if (report["fixture_sha256"] != BUNDLE_SHA or set(cases) != CASES - {"rich_3006"}
                    or not all(case["results"]["base"]["gate_verdict"] == "failed"
                               and case["results"]["reference"]["gate_verdict"] == "passed"
                               for case in cases.values())):
                parser.error("Expected issue-derived checks with a failing base and passing reference")
            contracts = {issue: case["probe_source"] for issue, case in cases.items()}
            comparison = ("--verification-contract-ab", ("syntax_guard", "behavior_contract"))
        elif args.edit_retry:
            comparison = ("--verification-edit-ab", ("grounded", "syntax_guard"))
        else:
            comparison = ("--verification-grounding-ab", ("verification", "grounded"))
        write_kernel(args.directory / "kernel", APPROVED_PAYLOAD_SHA, comparison=comparison, contracts=contracts)
        print(json.dumps({"kernel": KERNEL, "payload_sha256": APPROVED_PAYLOAD_SHA,
                          "arms": comparison[1]}, indent=2), flush=True)
    else:
        if not (args.inputs and args.deps):
            parser.error("Provide --inputs and --deps when staging a new dataset")
        print(json.dumps(stage(args.inputs, args.deps, args.directory), indent=2), flush=True)


if __name__ == "__main__":
    main()
