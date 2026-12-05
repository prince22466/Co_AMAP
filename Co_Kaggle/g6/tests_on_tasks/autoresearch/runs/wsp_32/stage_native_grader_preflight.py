"""Stage a CPU preflight of the unchanged official verifier and its Requests fixtures."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from stage_native_verification_kaggle import (
    APPROVED_PAYLOAD_SHA, DATASET, FROZEN, KERNEL, PINNED_WHEEL, PYTHON312_IMAGE, TASK_SHA,
    WHEELHOUSE, checkout_import_source, competition_source, digest, requests_dependency_source,
)


def verifier_source(control_patch):
    return f"""import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from swegemma.config import EvalConfig
from swegemma.deduplication import resolve_task_snapshot_paths
from swegemma.harness.container_setup import extract_snapshot
from swegemma.harness.verification import verify_task
from swegemma.models import load_tasks
from swegemma.sandbox import SubprocessManager

output = Path('/kaggle/working/native-grader-preflight')
output.mkdir(exist_ok=True)
tasks_path = native_data_dir / 'tasks.jsonl'
assert sha256(tasks_path.read_bytes()).hexdigest() == {TASK_SHA!r}
wheels_dir = native_data_dir / 'wheels'
snapshots_dir = native_data_dir / 'snapshots'
config = EvalConfig(tasks_path=tasks_path, snapshots_dir=snapshots_dir, results_dir=output,
                    submission_dir=output, models=None, wheels_dir=wheels_dir, sandbox='subprocess',
                    timeout_seconds=30, verification_timeout_seconds=300)
platform = SubprocessManager(timeout_seconds=30)
checks = {{'requests_7433': [('', 'unmodified'), ({control_patch!r}, 'v8_control')],
          'requests_7315': [(None, 'published_reference')]}}
report = {{'task_index_sha256': {TASK_SHA!r}, 'dependency_versions': list(fixture_versions),
          'official_wheel_sha256': {PINNED_WHEEL!r}, 'grades': {{}}}}

def verify_import_origin():
    task = next(task for task in load_tasks(tasks_path) if task.instance_id == 'requests_7315')
    snapshot, base, patch = resolve_task_snapshot_paths(snapshots_dir, task.instance_id, task.repo)
    identifier = platform.start()
    try:
        extract_snapshot(platform, identifier, snapshot, base_snapshot_path=base, patch_path=patch)
        command = "cd /workspace && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -c 'import requests; print(requests.__file__)'"
        old = platform.exec(identifier, command)
        enable_checkout_imports()
        new = platform.exec(identifier, command)
        expected = (platform.sandboxes[identifier]['workspace'] / 'src').resolve()
        assert old.exit_code == new.exit_code == 0, (old.stderr, new.stderr)
        assert Path(new.stdout.strip()).resolve().is_relative_to(expected), new.stdout
        return {{'before': old.stdout.strip(), 'after': new.stdout.strip(), 'expected_checkout_src': str(expected)}}
    finally:
        platform.stop(identifier)


async def run():
    report['requests_import_origin'] = verify_import_origin()
    print('Requests import origin:', report['requests_import_origin'], flush=True)
    for task in load_tasks(tasks_path):
        if task.instance_id not in checks:
            continue
        snapshot, base, snapshot_patch = resolve_task_snapshot_paths(snapshots_dir, task.instance_id, task.repo)
        assert snapshot.is_file(), snapshot
        for patch, label in checks[task.instance_id]:
            if patch is None:
                patch = task.patch
            assert task.test_patch
            result = await verify_task(platform, config, task, snapshot,
                                       base_snapshot_path=base, patch_path=snapshot_patch, agent_patch=patch)
            output_text = result.test_output or ''
            identity = task.instance_id + '_' + label
            (output / (identity + '.log')).write_text(output_text, encoding='utf-8')
            report['grades'][identity] = {{
                'resolved': result.resolved, 'exit_code': result.test_exit_code, 'error': result.error,
                'patch_sha256': sha256(patch.encode()).hexdigest(),
                'fixture_recursion_errors': output_text.count("recursive dependency involving fixture 'httpbin"),
                'summary': list(dict.fromkeys(line.strip() for line in output_text.splitlines()
                                              if re.search(r'\\d+ (?:passed|failed|errors?)', line.strip())))[-4:],
            }}
            (Path('/kaggle/working') / 'native_grader_preflight.json').write_text(json.dumps(report, indent=2) + '\\n')
            print(identity, report['grades'][identity], flush=True)

try:
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(lambda: asyncio.run(run())).result()
finally:
    platform.cleanup_all()
"""


def stage(directory, pilot):
    with ZipFile(pilot / "control_diagnostics.zip") as archive:
        patch_path, = [name for name in archive.namelist() if name.endswith("/patches/requests_7433_returned.patch")]
        patch = archive.read(patch_path).decode("utf-8")
    audited = json.loads((pilot / "v8_patch_replay.json").read_bytes())
    control = audited["cases"]["requests_7433"]["control"]
    if control["patch_sha256"] != digest(patch.encode()) or control["published_focused"]["exit_code"] != 0:
        raise ValueError("Expected the exact v8 control patch that passed the published focused check")
    original = json.loads(FROZEN.read_bytes())
    wheel_setup = "".join(original["cells"][2]["source"])
    verify_wheel = f"""from pathlib import Path
from hashlib import sha256
package, = Path('/kaggle/input/datasets/{WHEELHOUSE}').glob('swegemma-0.2.11-py3-none-any.whl')
assert sha256(package.read_bytes()).hexdigest() == {PINNED_WHEEL!r}
"""
    code = (competition_source(), verify_wheel, wheel_setup, requests_dependency_source(),
            checkout_import_source(), verifier_source(patch))
    notebook = {key: original[key] for key in ("metadata", "nbformat", "nbformat_minor")}
    notebook["cells"] = []
    for body in code:
        compile(body, "<native-grader-preflight>", "exec")
        notebook["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                                  "outputs": [], "source": body.splitlines(keepends=True)})
    directory.mkdir(parents=True, exist_ok=True)
    filename = "verification-harness.ipynb"
    contents = (json.dumps(notebook) + "\n").encode()
    (directory / filename).write_bytes(contents)
    (directory / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": "G6 Formal Verification Harness", "code_file": filename,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
        "enable_internet": False, "dataset_sources": [DATASET, WHEELHOUSE], "model_sources": [],
        "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [],
        "docker_image_pinning_type": "original", "docker_image": PYTHON312_IMAGE,
    }, indent=2) + "\n", encoding="utf-8")
    return {"kernel": KERNEL, "notebook_sha256": digest(contents), "payload_sha256": APPROVED_PAYLOAD_SHA,
            "official_wheel_sha256": PINNED_WHEEL, "requests_7433_patch_sha256": control["patch_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.directory, args.pilot), indent=2))
