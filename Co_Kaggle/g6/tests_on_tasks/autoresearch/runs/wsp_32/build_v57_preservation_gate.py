"""Add a graded champion preservation case to the two native repair replays."""

import argparse
import gzip
import hashlib
import io
import json
import shlex
import tarfile
import tempfile
import zipfile
from pathlib import Path

from audit_replay_failure_evidence import OBSERVED
from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from build_v38_feedback_replays import digest, read_pinned
from build_v39_reread_replays import load_matcher
from build_v43_verified_repairs import git_apply, pytest_result
from build_v54_native_crossovers import TASK_SHA
from build_v55_native_rollouts import ADAPTATION
from remote_v45_repair_rollouts import matches_seed_failure, seed_snapshot


ISSUE = "rich_3006"
SOURCE_PATH = "rich/repr.py"
TEST_PATH = "tests/test_repr.py"
COMMAND = "python -m pytest -q -o addopts= --tb=no -r f " + TEST_PATH
FAILED_TEST = f"{TEST_PATH}::test_rich_repr_auto"
SNAPSHOT_SHA = "4e30c3acf40c6efe567b2283154d6145dfefc4a3644bace784f223c9a5607a0f"
OBSERVED_SHA = "4c92ee0a0208c8138a87c96ce0aed2e72aae1a0b517b45108a9f8b926a52b941"
PROMPT_SHA = "43e3cbecaecfbdd05403edf0e56f1d72b9ba438c4321172bd97d096085ff8ba4"
BASE_FIXTURE_SHA = "1038d7bc43c18afeeaeafaf45286afcdcfaf3314d30e1ec2e8c009b7bfc0d008"


def source_zip(snapshot, repo, base_commit):
    with snapshot.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SNAPSHOT_SHA:
            raise ValueError("Expected the published preservation snapshot")
    with tarfile.open(snapshot) as archive:
        members = [member for member in archive.getmembers() if ".git" not in Path(member.name).parts]
        archive.extractall(repo, members=members, filter="data")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for path in sorted(repo.rglob("*")):
            if path.is_file():
                relative = path.relative_to(repo).as_posix()
                archive.writestr(zipfile.ZipInfo(f"rich-{base_commit}/{relative}"), path.read_bytes(),
                                 compress_type=zipfile.ZIP_DEFLATED)
    return payload.getvalue()


def build(args):
    rows = [json.loads(line) for line in read_pinned(args.task_index, TASK_SHA).splitlines()]
    tasks = {task["instance_id"]: task for task in rows}
    task = tasks[ISSUE]
    corpus = json.loads(gzip.decompress(read_pinned(OBSERVED, OBSERVED_SHA)))
    observed, = [row for row in corpus if row["prompt_sha"] == PROMPT_SHA]
    if (observed["issue"], observed["action"], observed["outcome_status"], observed["filepath"]) != (
        ISSUE, "edit_file", "ok", SOURCE_PATH
    ):
        raise ValueError("Expected the champion's observed edit and its original input")
    with zipfile.ZipFile(io.BytesIO(read_pinned(args.base_bundle, BASE_FIXTURE_SHA))) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    fixture = json.loads(entries["rollouts.json"])
    used_ids = {rows[index]["instance_id"] for index in QUICK_30_IDX} | HOLDOUT_IDS | {ADAPTATION}
    used_ids |= {row["issue"] for group in ("cases", "controls") for row in fixture[group]}
    used_snapshots = {(tasks[issue]["repo"], tasks[issue]["base_commit"]) for issue in used_ids}
    if (task["repo"], task["base_commit"]) in used_snapshots:
        raise ValueError("The preservation case must use a separate development snapshot")
    matcher = load_matcher(args.edit_wheel)

    with tempfile.TemporaryDirectory(prefix="wsp-v57-preserve-") as directory:
        scratch = Path(directory)
        source = scratch / "source"
        source.mkdir()
        source_bytes = source_zip(args.snapshot, source, task["base_commit"])
        test_patch = task["test_patch"].encode()
        git_apply(source, test_patch)
        source_file = (source / SOURCE_PATH).read_bytes()
        test_sha = digest((source / TEST_PATH).read_bytes())
        case = {"issue": ISSUE, "base_commit": task["base_commit"], "command": COMMAND,
                "tokens": observed["tokens"], "initial_source_sha256": {SOURCE_PATH: digest(source_file)},
                "test_sha256": {TEST_PATH: test_sha},
                "expected_seed_failure": {"exit_code": 1, "diagnostic": "test_rich_repr_auto"}}
        files = {f"snapshots/{ISSUE}.zip": source_bytes,
                 f"snapshots/{ISSUE}.observed.patch": b"",
                 f"snapshots/{ISSUE}.tests.patch": test_patch}
        packaged = scratch / "packaged"
        snapshots = packaged / "snapshots"
        snapshots.mkdir(parents=True)
        for name, body in files.items():
            (packaged / name).write_bytes(body)
        stage = scratch / "stage"
        stage.mkdir()
        repo = seed_snapshot(packaged, case, stage)
        pytest_args = shlex.split(COMMAND)[1:]
        baseline = pytest_result(repo, ISSUE, pytest_args, args.assets)
        log = baseline.get("details", {}).get("stdout", "").replace("\\", "/")
        if not matches_seed_failure(case, baseline) or f"FAILED {FAILED_TEST}" not in log:
            raise ValueError("The unchanged source must fail the targeted published assertion")
        edit = observed["arguments"]
        result = matcher(source_file.decode(), edit["old_string"], edit["new_string"], edit["allow_multiple"])
        if result.error_message or result.strategy != "exact" or result.occurrences != 1:
            raise ValueError("The observed edit must apply exactly once")
        updated = result.new_content.encode()
        (repo / SOURCE_PATH).write_bytes(updated)
        passing = pytest_result(repo, ISSUE, pytest_args, args.assets)
        if passing.get("exit_code") != 0 or " passed" not in passing["stdout"]:
            raise ValueError("The archived champion edit did not pass the published tests")
        read_pinned(repo / TEST_PATH, test_sha)

    fixture["preservation_issues"] = [ISSUE]
    fixture["cases"].append(case)
    entries.update(files)
    entries["rollouts.json"] = json.dumps(fixture, separators=(",", ":")).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w") as archive:
        for name, body in sorted(entries.items()):
            archive.writestr(zipfile.ZipInfo(name), body, compress_type=zipfile.ZIP_DEFLATED)
    return {"issue": ISSUE, "bundle_sha256": digest(args.output.read_bytes()), "source_snapshot_sha256": SNAPSHOT_SHA,
            "base_bundle_sha256": BASE_FIXTURE_SHA, "observed_corpus_sha256": OBSERVED_SHA,
            "observed_prompt_sha256": PROMPT_SHA, "prompt_tokens": len(case["tokens"]), "command": COMMAND,
            "initial_source_sha256": case["initial_source_sha256"], "test_sha256": case["test_sha256"],
            "passing_source_sha256": digest(updated), "baseline_failure": FAILED_TEST,
            "passing_result": passing["stdout"].splitlines()[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base-bundle", "snapshot", "task-index", "edit-wheel", "assets", "output", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    report = build(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
