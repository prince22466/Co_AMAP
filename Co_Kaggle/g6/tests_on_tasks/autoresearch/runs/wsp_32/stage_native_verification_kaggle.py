"""Stage a portable same-adapter verification pilot with the frozen evaluator."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from build_v54_native_crossovers import TASK_SHA
from prepare_verification_harness_kaggle import (
    APPROVED_PAYLOAD_SHA, DATASET, KERNEL, MODEL, PAYLOAD, PYTHON312_IMAGE, WHEELHOUSE, WSP,
)
from remote_v31_dispatch_replays import CHAMPION_SHA


PILOT_IDS = ("requests_7433", "fastapi_14479", "rich_3130", "rich_3506")
GATED_PILOT_IDS = ("requests_7433", "fastapi_14479", "rich_3130")
STAGE_SPLITS = {"pilot": 15, "quick15": 15, "quick30": 30}
CHAMPION = WSP.parents[1] / "submission_nb/artifacts/submission_40.zip"
TASKS = WSP.parents[1] / "competition_material/competition_data/tasks.jsonl"
FROZEN = WSP / "kaggle_eval_kernel/gemma-4-developer-agent-testing_v12_wsp.ipynb"
FILES = ("agent.yaml", "eval_config.yaml", "instruction.md")
REQUESTS_FIXTURES = (
    "pytest-httpbin==2.1.0", "httpbin==0.10.2", "Flask==2.2.5", "Werkzeug==2.3.8",
    "flasgger==0.9.7.1", "brotlicffi==1.2.1.0", "greenlet==3.2.5",
)
PINNED_WHEEL = "9ad876581f3acde8ec3c369858f0834e2b9f41a3cffce3ca42f09cb090aea9d3"

REPRODUCE = """REPRODUCE (one focused tool call after locating the source):
- Turn the public issue into observable inputs and expected results. Cover the
  requested forms and one nearby case that should keep working. For a class or
  function, exercise the public caller when the symptom crosses that boundary.
- Run one small check on the original source. Use a targeted existing pytest
  node, or put a short executable check in /tmp and execute it via run_command.
  Keep the same command for after the edit. An assertion on the reported
  behavior is useful evidence. A missing test, import or fixture means choose
  one workable alternative, then continue with the source you have inspected.

"""

VERIFY = """PROVE (after the first successful edit):
- Rerun the exact check with the same inputs and expected results. A failure
  on a second requested form identifies work still needed. Preserve existing
  behavior and the valid part of your fix while repairing that failure.
- Use the actual assertion and current source to make a targeted correction,
  then run the same command again. A successful broad suite can miss the issue.
- Run git diff --check and inspect the changed paths and diff. Repair unrelated
  changes or accidental repetition before submitting.
- If the check is blocked by setup, or time is short, retain a defensible patch
  and describe the exact unverified case. A failure on the candidate is evidence
  to act on while budget remains.

"""


def digest(body):
    return hashlib.sha256(body).hexdigest()


def candidate_prompt(original):
    patch = "\nPATCH ("
    prove = "\nPROVE ("
    stop = "\nSTOP:"
    if any(original.count(marker) != 1 for marker in (patch, prove, stop)):
        raise ValueError("The champion instruction structure differs from the pinned design")
    return (original[:original.index(patch) + 1] + REPRODUCE
            + original[original.index(patch) + 1:original.index(prove) + 1]
            + VERIFY + original[original.index(stop) + 1:])


def pilot_provenance(issues=PILOT_IDS):
    body = TASKS.read_bytes()
    if digest(body) != TASK_SHA:
        raise ValueError("Published task index hash differs from the scorer fixture")
    rows = [json.loads(line) for line in body.splitlines()]
    by_id = {row["instance_id"]: row for row in rows}
    protected = HOLDOUT_IDS | {rows[i]["instance_id"] for i in QUICK_30_IDX}
    snapshot = lambda row: (row["repo"], row["base_commit"])
    reserved = {snapshot(by_id[issue]) for issue in protected}
    selected = {snapshot(by_id[issue]) for issue in issues}
    if set(issues) & protected or selected & reserved or len(selected) != len(issues):
        raise ValueError("Pilot snapshots overlap the frozen scored or reserved snapshots")
    return {issue: list(snapshot(by_id[issue])) for issue in issues}


def competition_source():
    return f"""import hashlib
from pathlib import Path

inputs = Path('/kaggle/input')
indexes = sorted(inputs.rglob('tasks.jsonl'))
matching = {{path.parent.resolve() for path in indexes
            if hashlib.sha256(path.read_bytes()).hexdigest() == {TASK_SHA!r}
            and (path.parent / 'snapshots').is_dir() and (path.parent / 'wheels').is_dir()}}
if len(matching) != 1:
    print('Candidate task indexes:', [str(path) for path in indexes], flush=True)
    print('Attached input roots:', sorted(path.name for path in inputs.iterdir()), flush=True)
    competitions = inputs / 'competitions'
    if competitions.is_dir():
        print('Competition input roots:', sorted(path.name for path in competitions.iterdir()), flush=True)
    raise FileNotFoundError('The attached inputs do not contain exactly one complete pinned competition dataset.')
native_data_dir, = matching
print('Pinned competition dataset:', str(native_data_dir), flush=True)
"""


def setup_source(files, config_sha):
    return f"""import hashlib
import shutil
import zipfile
from pathlib import Path

pilot_root = Path('/tmp/g6-native-verification')
pilot_root.mkdir(exist_ok=False)
source = Path('/kaggle/input/datasets/{DATASET}/{PAYLOAD}')
if not source.is_file():
    source, = list(Path('/kaggle/input').rglob({PAYLOAD!r}))
assert hashlib.sha256(source.read_bytes()).hexdigest() == {APPROVED_PAYLOAD_SHA!r}
with zipfile.ZipFile(source) as archive:
    target = pilot_root / 'adapters/wsp_r1'
    target.mkdir(parents=True)
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        (target / name).write_bytes(archive.read('arm_adapters/champion/' + name))
for name, data in {files!r}.items():
    (pilot_root / name).write_bytes(data)
assert hashlib.sha256((target / 'adapter_config.json').read_bytes()).hexdigest() == {config_sha!r}
assert hashlib.sha256((target / 'adapter_model.safetensors').read_bytes()).hexdigest() == {CHAMPION_SHA!r}
"""


def requests_dependency_source():
    return f"""import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

fixture_archive = Path('/kaggle/input/datasets/{DATASET}/{PAYLOAD}')
if not fixture_archive.is_file():
    fixture_archive, = list(Path('/kaggle/input').rglob({PAYLOAD!r}))
assert hashlib.sha256(fixture_archive.read_bytes()).hexdigest() == {APPROVED_PAYLOAD_SHA!r}
fixture_root = Path('/tmp/g6-requests-fixtures')
fixture_root.mkdir(exist_ok=False)
with zipfile.ZipFile(fixture_archive) as archive:
    for name in archive.namelist():
        if name.startswith('test_wheels/') and name.endswith('.whl'):
            (fixture_root / Path(name).name).write_bytes(archive.read(name))
fixture_versions = {REQUESTS_FIXTURES!r}
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                '--no-index', '--force-reinstall', '--find-links', str(fixture_root), *fixture_versions], check=True)
subprocess.run([sys.executable, '-c', 'import pytest_httpbin.plugin, httpbin, flask'], check=True)
"""


def checkout_import_source():
    return """import os
from pathlib import Path
from swegemma.sandbox import subprocess as native_sandbox

_official_environment = native_sandbox.build_sanitized_env

def _checkout_environment(*, work_dir, tmp_dir, extra_env):
    environment = _official_environment(work_dir=work_dir, tmp_dir=tmp_dir, extra_env=extra_env)
    source = Path(work_dir) / 'src'
    if source.is_dir():
        inherited = environment.get('PYTHONPATH')
        environment['PYTHONPATH'] = os.pathsep.join((str(source), inherited)) if inherited else str(source)
    return environment

def enable_checkout_imports():
    global checkout_imports_active
    native_sandbox.build_sanitized_env = _checkout_environment
    checkout_imports_active = True
"""


def gate_source(embedded):
    return f"""import sys
import types
from hashlib import sha256
from pathlib import Path

package, = Path('/kaggle/input/datasets/{WHEELHOUSE}').glob('swegemma-0.2.11-py3-none-any.whl')
assert sha256(package.read_bytes()).hexdigest() == {PINNED_WHEEL!r}
native_verification_sha256 = {{}}
for name, body in {embedded!r}.items():
    native_verification_sha256[name] = sha256(body.encode()).hexdigest()
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(body, name + '.py', 'exec'), module.__dict__)
from native_tool_verification import native_policy
"""


def evaluation_source(evaluate, metrics, candidate, provenance, stage_name, run_name, guards=None,
                      generate_checks=False, compact_retries=False, preserve_tests=False, source_locations=False,
                      compact_read_retries=False, ground_generated_checks=False, inline_issue_definitions=False):
    return f"""import json
from contextlib import nullcontext
from hashlib import sha256

assert sha256(TASKS_PATH.read_bytes()).hexdigest() == {TASK_SHA!r}
stage_name = {stage_name!r}
run_name = {run_name!r}
provenance = {provenance!r}
guards = {guards!r}
generate_checks = {generate_checks!r}
compact_retries = {compact_retries!r}
preserve_tests = {preserve_tests!r}
source_locations = {source_locations!r}
compact_read_retries = {compact_read_retries!r}
ground_generated_checks = {ground_generated_checks!r}
inline_issue_definitions = {inline_issue_definitions!r}
if generate_checks:
    from generated_contract_verification import check_protocol, make_synthesizer
    synthesize = make_synthesizer(server_instance.base_url, INFERENCE_API_KEY,
                                  WORKING_DIR / 'generated_issue_checks.jsonl')
TASK_IDS = list(provenance) if stage_name == 'pilot' else []
if TASK_IDS:
    assert set(TASK_IDS).isdisjoint(tasks[i].instance_id for i in QUICK_30)
    for item in tasks:
        if item.instance_id in provenance:
            assert [item.repo, item.base_commit] == provenance[item.instance_id]
expected_ids = TASK_IDS or [tasks[i].instance_id for i in TASK_Indices]
assert ADAPTER_SHA256 == {CHAMPION_SHA!r}
candidate = {candidate!r}
original = (AGENT_DIR / 'instruction.md').read_text(encoding='utf-8')
original_sha = sha256(original.encode()).hexdigest()
candidate_sha = sha256(candidate.encode()).hexdigest()
eval_code, metrics_code = {evaluate!r}, {metrics!r}
eval_cell = compile(eval_code, '<frozen-evaluation-cell>', 'exec')
metrics_cell = compile(metrics_code, '<frozen-metrics-cell>', 'exec')
comparison = {{'stage': stage_name, 'run_name': run_name, 'task_ids': expected_ids,
               'task_index_sha256': {TASK_SHA!r}, 'adapter_sha256': ADAPTER_SHA256,
               'pilot_snapshots': provenance, 'arms': {{}},
               'frozen_eval_cell_sha256': sha256(eval_code.encode()).hexdigest(),
               'frozen_export_cell_sha256': sha256(metrics_code.encode()).hexdigest(),
               'checkout_imports': globals().get('checkout_imports_active', False),
               'native_verification_sha256': globals().get('native_verification_sha256', {{}}),
               'generated_issue_checks': generate_checks,
               'compact_edit_retries': compact_retries,
               'preserve_existing_tests': preserve_tests,
               'issue_source_locations': source_locations,
               'compact_read_retries': compact_read_retries,
               'ground_generated_checks': ground_generated_checks,
               'inline_issue_definitions': inline_issue_definitions,
               'requests_fixture_versions': list(globals().get('fixture_versions', ()))}}
if generate_checks:
    comparison['certificate_protocol'] = check_protocol()
if generate_checks and preserve_tests:
    from existing_test_verification import verify_checkpoint_protocol
    comparison['checkpoint_protocol'] = verify_checkpoint_protocol()
if preserve_tests:
    from existing_test_verification import verify_preservation_checkpoint_protocol
    comparison['preservation_checkpoint_protocol'] = verify_preservation_checkpoint_protocol()
if guards:
    comparison['issue_check_sha256'] = {{k: sha256(v.encode()).hexdigest() for k, v in guards.items()}}
variants = [('issue_check', candidate)]
if stage_name == 'pilot':
    variants.insert(0, ('control', original))
try:
    for arm, prompt in variants:
        submission_x = run_name + '-' + arm + '-'
        AUTORESEARCH_RUN['iter_id'] = submission_x.rstrip('-')
        (AGENT_DIR / 'instruction.md').write_text(prompt, encoding='utf-8', newline='\\n')
        policy = (native_policy(guards, synthesize if generate_checks else None,
                                compact_retries=compact_retries, preserve_tests=preserve_tests,
                                source_locations=source_locations, compact_read_retries=compact_read_retries,
                                ground_generated_checks=ground_generated_checks,
                                inline_issue_definitions=inline_issue_definitions)
                  if guards is not None and arm == 'issue_check' else nullcontext())
        with policy:
            exec(eval_cell, globals())
        exec(metrics_cell, globals())
        scores = json.loads((WORKING_DIR / 'neon_metrics.json').read_bytes())
        assert [row['instance_id'] for row in TEST_RECORDS] == expected_ids
        assert scores['adapter_sha256'] == {CHAMPION_SHA!r} and scores['enable_lora']
        labeled = WORKING_DIR / f'{{arm}}_diagnostics.zip'
        shutil.move(str(DIAGNOSTICS_ZIP), labeled)
        comparison['arms'][arm] = {{
            'solved': scores['solved'], 'attempted': scores['attempted'],
            'resolved_ids': scores['resolved_ids'],
            'instruction_sha256': original_sha if arm == 'control' else candidate_sha,
            'diagnostics': labeled.name,
            'cases': [{{'issue': row['instance_id'], 'resolved': bool(row.get('resolved') is True),
                       'stop_reason': row.get('stop_reason'), 'patch_chars': row.get('patch_chars')}}
                      for row in TEST_RECORDS],
        }}
        if stage_name == 'quick15' and scores['solved'] >= 7:
            bundle = WORKING_DIR / f"submission_wsp_{{run_name}}_{{scores['solved']}}of15_{{ADAPTER_SHA256[:12]}}.zip"
            with zipfile.ZipFile(bundle, 'x', compression=zipfile.ZIP_DEFLATED) as z:
                for name in (*{FILES!r}, 'adapters/wsp_r1/adapter_config.json',
                             'adapters/wsp_r1/adapter_model.safetensors'):
                    z.write(AGENT_DIR / name, name)
            comparison['winning_submission'] = {{'name': bundle.name, 'sha256': sha256(bundle.read_bytes()).hexdigest()}}
        (WORKING_DIR / f'native_verification_{{stage_name}}.json').write_text(json.dumps(comparison, indent=2) + '\\n')
        print(json.dumps(comparison['arms'][arm]), flush=True)
finally:
    server_instance.stop()
"""


def stage(directory, stage_name="pilot", run_name="native-verification", *,
          gate_fixture=None, restore_requests=False, checkout_imports=False,
          native_edit_guard=False, generate_checks=False, compact_retries=False, preserve_tests=False,
          source_locations=False, compact_read_retries=False, ground_generated_checks=False,
          inline_issue_definitions=False):
    if ground_generated_checks and not generate_checks:
        raise ValueError("API grounding requires generated issue checks")
    if inline_issue_definitions and not source_locations:
        raise ValueError("Inline definitions require public-issue source locations")
    provenance = (pilot_provenance(GATED_PILOT_IDS if gate_fixture or generate_checks else PILOT_IDS)
                  if stage_name == "pilot" else {})
    native_checks = (native_edit_guard, generate_checks, compact_retries, preserve_tests, source_locations,
                     compact_read_retries)
    guards = {} if any(native_checks) else None
    if gate_fixture:
        report = json.loads(gate_fixture.read_bytes())
        rows = report["cases"]
        if (stage_name != "pilot" or report["task_index_sha256"] != TASK_SHA
                or set(rows) != {"requests_7433", "rich_3130"}
                or any(row["snapshot"] != provenance[issue]
                       or not row["outcomes"]["base"].startswith("1 failed, 1 passed")
                       or not row["outcomes"]["reference"].startswith("2 passed") for issue, row in rows.items())):
            raise ValueError("Use the validated public-issue checks on the disjoint development cases only")
        guards = {issue: row["probe_source"] for issue, row in rows.items()}
    with ZipFile(CHAMPION) as packed:
        files = {name: packed.read(name) for name in FILES}
        config_sha = digest(packed.read("adapters/wsp_r1/adapter_config.json"))
        adapter = packed.read("adapters/wsp_r1/adapter_model.safetensors")
        if digest(adapter) != CHAMPION_SHA:
            raise ValueError("Expected the exact champion adapter")
    original = json.loads(FROZEN.read_bytes())
    cells = original["cells"]
    source = lambda index: "".join(cells[index]["source"])
    prepare = source(4)
    begin, end = prepare.index("# Rolling Kaggle dataset"), prepare.index("def get_submission_model")
    prepare = (prepare[:begin] + "Submission_DIR = pilot_root\n"
               + f"AUTORESEARCH_RUN = {{'expected_adapter_sha256': {CHAMPION_SHA!r}, "
               + f"'split': {STAGE_SPLITS[stage_name]}}}\n\n"
               + prepare[end:])
    original_prompt = files["instruction.md"].decode("utf-8").replace("\r\n", "\n")
    candidate = original_prompt if guards is not None else candidate_prompt(original_prompt)
    setup_tasks = source(6).replace("Path('/kaggle/input/competitions/gemma-4-developer-agent')", "native_data_dir", 1)
    if setup_tasks == source(6):
        raise ValueError("The frozen notebook competition path changed")
    setup = [competition_source(), source(2)]
    if restore_requests:
        setup.append(requests_dependency_source())
    if checkout_imports:
        setup.append(checkout_import_source() + "\nenable_checkout_imports()\n")
    embedded = {}
    if guards is not None:
        modules = ["submission_verification", "native_tool_verification"]
        if generate_checks or preserve_tests:
            modules.append("generated_contract_verification")
        if preserve_tests:
            modules.append("existing_test_verification")
        if source_locations or compact_read_retries:
            modules.append("issue_source_hints")
        for name in modules:
            embedded[name] = Path(__file__).with_name(name + ".py").read_text(encoding="utf-8")
        setup.append(gate_source(embedded))
    code = [*setup, setup_source(files, config_sha), prepare, source(5),
            setup_tasks, source(8), source(10),
            source(13), source(14), evaluation_source(source(15), source(19), candidate, provenance,
                                                       stage_name, run_name, guards, generate_checks,
                                                       compact_retries, preserve_tests, source_locations,
                                                       compact_read_retries, ground_generated_checks,
                                                       inline_issue_definitions)]
    notebook = {key: original[key] for key in ("metadata", "nbformat", "nbformat_minor")}
    notebook["cells"] = []
    for index, body in enumerate(code):
        compile(body, f"<native-verification-cell-{index}>", "exec")
        notebook["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                                  "outputs": [], "source": body.splitlines(keepends=True)})
    directory.mkdir(parents=True, exist_ok=True)
    filename = "verification-harness.ipynb"
    contents = (json.dumps(notebook) + "\n").encode()
    (directory / filename).write_bytes(contents)
    metadata = (json.dumps({
        "id": KERNEL, "title": "G6 Formal Verification Harness", "code_file": filename,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": False, "dataset_sources": [DATASET, WHEELHOUSE], "model_sources": [MODEL],
        "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [], "machine_shape": "NvidiaL4",
        "docker_image_pinning_type": "original", "docker_image": PYTHON312_IMAGE,
    }, indent=2) + "\n").encode()
    (directory / "kernel-metadata.json").write_bytes(metadata)
    checkpoint_protocol = None
    preservation_checkpoint_protocol = None
    if generate_checks and preserve_tests:
        from existing_test_verification import verify_checkpoint_protocol

        checkpoint_protocol = verify_checkpoint_protocol()
    if preserve_tests:
        from existing_test_verification import verify_preservation_checkpoint_protocol

        preservation_checkpoint_protocol = verify_preservation_checkpoint_protocol()
    return {"kernel": KERNEL, "notebook_sha256": digest(contents), "payload_sha256": APPROVED_PAYLOAD_SHA,
            "kernel_metadata_sha256": digest(metadata),
            "adapter_sha256": CHAMPION_SHA, "stage": stage_name, "run_name": run_name, "pilot_snapshots": provenance,
            "issue_check_sha256": {k: digest(v.encode()) for k, v in (guards or {}).items()},
            "native_verification_sha256": {k: digest(v.encode()) for k, v in embedded.items()},
            "generated_issue_checks": generate_checks,
            "compact_edit_retries": compact_retries,
            "preserve_existing_tests": preserve_tests,
            "issue_source_locations": source_locations,
            "compact_read_retries": compact_read_retries,
            "ground_generated_checks": ground_generated_checks,
            "inline_issue_definitions": inline_issue_definitions,
            "checkpoint_protocol": checkpoint_protocol,
            "preservation_checkpoint_protocol": preservation_checkpoint_protocol,
            "checkout_imports": checkout_imports,
            "requests_fixture_versions": list(REQUESTS_FIXTURES) if restore_requests else [],
            "control_instruction_sha256": digest(original_prompt.encode()),
            "candidate_instruction_sha256": digest(candidate.encode()),
            "frozen_eval_cell_sha256": digest(source(15).encode()), "frozen_export_cell_sha256": digest(source(19).encode())}


def revise_scored_notebook(contents, stage_name, run_name, next_stage, next_run):
    """Change only the run name and split of an already pinned scored notebook."""
    if stage_name not in {"quick15", "quick30"} or next_stage not in {"quick15", "quick30"}:
        raise ValueError("Pinned scored notebooks use QUICK_15 or QUICK_30")
    setup = f"AUTORESEARCH_RUN = {{'expected_adapter_sha256': {CHAMPION_SHA!r}, 'split': "
    fields = {
        f"stage_name = {stage_name!r}": f"stage_name = {next_stage!r}",
        f"run_name = {run_name!r}": f"run_name = {next_run!r}",
        f"{setup}{STAGE_SPLITS[stage_name]}}}": f"{setup}{STAGE_SPLITS[next_stage]}}}",
    }
    return revise_notebook_lines(contents, fields)


def revise_notebook_lines(contents, fields):
    notebook = json.loads(contents)
    seen = set()
    for cell in notebook["cells"]:
        for index, line in enumerate(cell["source"]):
            key = line.removesuffix("\n")
            if key in fields:
                if key in seen:
                    raise ValueError(f"Duplicate scored notebook setting {key}")
                seen.add(key)
                cell["source"][index] = fields[key] + ("\n" if line.endswith("\n") else "")
    if seen != fields.keys():
        raise ValueError("The scored notebook is missing one or more run settings")
    return (json.dumps(notebook) + "\n").encode()


def quick20_provenance(issues):
    if len(issues) != 20 or len(set(issues)) != 20:
        raise ValueError("QUICK_20 requires 20 distinct task IDs")
    return pilot_provenance(issues)


def quick20_selector_fields(parent_run_name, run_name, snapshots):
    checked = quick20_provenance(list(snapshots))
    if checked != snapshots:
        raise ValueError("QUICK_20 snapshots differ from the pinned task index")
    disjoint_ids = "    assert set(TASK_IDS).isdisjoint(tasks[i].instance_id for i in QUICK_30)"
    return {
        "stage_name = 'quick30'": "stage_name = 'quick20'",
        f"run_name = {parent_run_name!r}": f"run_name = {run_name!r}",
        "provenance = {}": f"provenance = {snapshots!r}",
        "TASK_IDS = list(provenance) if stage_name == 'pilot' else []":
            "TASK_IDS = list(provenance) if stage_name in {'pilot', 'quick20'} else []",
        disjoint_ids: disjoint_ids + " and {tuple(snapshot) for snapshot in provenance.values()}.isdisjoint("
                                     "(tasks[i].repo, tasks[i].base_commit) for i in QUICK_30)",
    }


def scored_notebook_fingerprint(contents, stage_name, run_name, *, quick20_snapshots=None):
    if stage_name == "quick20":
        fields = quick20_selector_fields("scored-fingerprint", run_name, quick20_snapshots or {})
        restored = revise_notebook_lines(contents, {new: old for old, new in fields.items()})
        return scored_notebook_fingerprint(restored, "quick30", "scored-fingerprint")
    return digest(revise_scored_notebook(contents, stage_name, run_name, "quick15", "scored-fingerprint"))


def restage_scored(source_directory, directory, next_stage, next_run):
    if source_directory.resolve() == directory.resolve():
        raise ValueError("Use a separate directory for the scored repeat or holdout")
    receipt = json.loads((source_directory / "staging.json").read_text(encoding="utf-8-sig"))
    filename = "verification-harness.ipynb"
    original = (source_directory / filename).read_bytes()
    if (digest(original) != receipt["notebook_sha256"] or receipt["kernel"] != KERNEL
            or receipt["payload_sha256"] != APPROVED_PAYLOAD_SHA or receipt["adapter_sha256"] != CHAMPION_SHA):
        raise ValueError("The scored notebook or inputs differ from the staging receipt")
    if next_run == receipt["run_name"]:
        raise ValueError("Use a distinct run name for the scored repeat or holdout")
    metadata = (source_directory / "kernel-metadata.json").read_bytes()
    if digest(metadata) != receipt["kernel_metadata_sha256"] or json.loads(metadata)["id"] != KERNEL:
        raise ValueError("The launch metadata differs from the scored run")
    stage_name, run_name = receipt["stage"], receipt["run_name"]
    if stage_name == "quick20":
        snapshots = receipt["quick20_snapshots"]
        fingerprint = scored_notebook_fingerprint(original, stage_name, run_name, quick20_snapshots=snapshots)
        if fingerprint != receipt["scored_notebook_fingerprint"]:
            raise ValueError("The scored QUICK_20 harness differs from the staging receipt")
        # QUICK_20 is derived from QUICK_30 using only these selector changes.
        fields = quick20_selector_fields(next_run, run_name, snapshots)
        contents = revise_notebook_lines(original, {new: old for old, new in fields.items()})
        if next_stage != "quick30":
            contents = revise_scored_notebook(contents, "quick30", next_run, next_stage, next_run)
        receipt.pop("quick20_snapshots")
        receipt.pop("paired_reference_kaggle_version", None)
        receipt["pilot_snapshots"] = {}
    else:
        contents = revise_scored_notebook(original, stage_name, run_name, next_stage, next_run)
        fingerprint = scored_notebook_fingerprint(original, stage_name, run_name)
    if scored_notebook_fingerprint(contents, next_stage, next_run) != fingerprint:
        raise ValueError("The scored harness changed beyond the run settings")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_bytes(contents)
    (directory / "kernel-metadata.json").write_bytes(metadata)
    return receipt | {"stage": next_stage, "run_name": next_run, "notebook_sha256": digest(contents),
                      "parent_notebook_sha256": receipt["notebook_sha256"], "scored_notebook_fingerprint": fingerprint}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGE_SPLITS, default="pilot")
    parser.add_argument("--run-name", default="native-verification")
    parser.add_argument("--from-scored", type=Path, help="Use the exact source of an already pinned scored notebook.")
    gates = parser.add_mutually_exclusive_group()
    gates.add_argument("--gate-fixture", type=Path, help="Use CPU-validated public-issue checks in the development pilot.")
    gates.add_argument("--native-edit-guard", action="store_true", help="Validate native edits without issue-specific probes.")
    gates.add_argument("--generate-issue-checks", action="store_true",
                       help="Generate bounded checks in a fresh model context and qualify against the original checkout.")
    parser.add_argument("--restore-requests-fixtures", action="store_true")
    parser.add_argument("--checkout-imports", action="store_true", help="Put each sandbox's src layout first.")
    parser.add_argument("--compact-edit-retries", action="store_true",
                        help="Shorten repeated failures for identical edits on identical source.")
    parser.add_argument("--preserve-existing-tests", action="store_true",
                        help="Check a matching existing test file on the original and candidate source.")
    parser.add_argument("--issue-source-locations", action="store_true",
                        help="Add definitions named in the public issue to the first successful source read.")
    parser.add_argument("--compact-read-retries", action="store_true",
                        help="Return a source outline after consecutive reads repeat a long Python range.")
    parser.add_argument("--ground-generated-checks", action="store_true",
                        help="Include original API declarations in the separate issue-check generation request.")
    parser.add_argument("--inline-issue-definitions", action="store_true",
                        help="Give a bounded excerpt for an issue definition whose implementation is beyond the first read.")
    args = parser.parse_args()
    if not args.run_name or not all(c.isascii() and (c.isalnum() or c in "-_") for c in args.run_name):
        parser.error("Use a run name with letters, digits, hyphens or underscores")
    if args.from_scored:
        if any((args.gate_fixture, args.restore_requests_fixtures, args.checkout_imports, args.native_edit_guard,
                args.generate_issue_checks, args.compact_edit_retries, args.preserve_existing_tests,
                args.issue_source_locations, args.compact_read_retries, args.ground_generated_checks,
                args.inline_issue_definitions)):
            parser.error("Use the pinned notebook settings with --from-scored")
        receipt = restage_scored(args.from_scored, args.directory, args.stage, args.run_name)
    else:
        receipt = stage(args.directory, args.stage, args.run_name, gate_fixture=args.gate_fixture,
                        restore_requests=args.restore_requests_fixtures, checkout_imports=args.checkout_imports,
                        native_edit_guard=args.native_edit_guard, generate_checks=args.generate_issue_checks,
                        compact_retries=args.compact_edit_retries, preserve_tests=args.preserve_existing_tests,
                        source_locations=args.issue_source_locations, compact_read_retries=args.compact_read_retries,
                        ground_generated_checks=args.ground_generated_checks,
                        inline_issue_definitions=args.inline_issue_definitions)
    print(json.dumps(receipt, indent=2))
