"""Build an action contrast and native repair fixtures from verified unchecked edits."""

import argparse
import gzip
import io
import json
import shlex
import tempfile
import zipfile
from difflib import unified_diff
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA, ToolResponseDecoder
from build_v38_feedback_replays import (
    HERE, TEMPLATE_SHA, digest, load_inputs, observed_diff, read_pinned, render_tool_extension,
)
from build_v43_verified_repairs import (
    AUDIT_SHA, FASTAPI_14479_SOURCE_SHA, VALIDATION_ARCHIVES, git_apply, heldout_start, patch_paths, pytest_result,
)
from remote_v45_repair_rollouts import TOOL_STOP, matches_seed_failure, seed_snapshot


PRESERVATION_BUNDLE_SHA = "4a725ea1cb359c23e5c9035eb954f6db95531f46e5d207c5cdcb941da953c9b9"
FITTING = ("fastapi_14479", "rich_3061")
NATIVE = {
    "fastapi_14794": ("tests/test_dependency_contextmanager.py", "tests/test_response_dependency.py"),
    "requests_6589": ("tests/test_utils.py",
                      "tests/test_requests.py::TestRequests::test_content_length_for_string_data_counts_bytes"),
}


def summary(check):
    output = check.get("details", check)
    lines = (output["stdout"] + "\n" + output["stderr"]).replace("\\", "/").splitlines()
    return {"exit_code": output["exit_code"], "summary": next((line for line in reversed(lines) if line.strip()), "")}


def pytest_command(target, plugins=()):
    return shlex.join(("python", "-m", "pytest", "-q", "-x", "-o", "addopts=", *plugins, target))


def check(repo, issue, command, assets):
    return pytest_result(repo, issue, shlex.split(command)[1:], assets)


def snapshot(repo, paths):
    return {path: (repo / path).read_bytes() for path in paths}


def source_diff(before, after):
    return "".join(
        line for path in before for line in unified_diff(
            before[path].decode().splitlines(keepends=True), after[path].decode().splitlines(keepends=True),
            fromfile=f"a/{path}", tofile=f"b/{path}",
        )
    ).encode()


def source_inputs(issue, task, audit_cases, observed, decoder, assets):
    if issue in VALIDATION_ARCHIVES:
        prefix, delta, _ = heldout_start(observed, issue, patch_paths(task["patch"])[0], decoder)
        archive = assets / f"wsp32-v43-{issue}/source.zip"
        return prefix, delta, read_pinned(archive, VALIDATION_ARCHIVES[issue]), False
    case = audit_cases[issue]
    prefix = observed[case["replay_prompt_sha256"]]
    archive = assets / f"wsp32-v37-{issue}/source.zip"
    sha = FASTAPI_14479_SOURCE_SHA if issue == "fastapi_14479" else case["source_archive_sha256"]
    return prefix, observed_diff(prefix, decoder, case), read_pinned(archive, sha), True


def case_checks(issue, task, command, native, prefix, delta, archive, archived_windows, scratch, assets):
    workspace = scratch / "expanded"
    with zipfile.ZipFile(io.BytesIO(archive)) as packed:
        packed.extractall(workspace)
    repo, = workspace.iterdir()
    if not repo.name.endswith(task["base_commit"]):
        raise ValueError("The archived source does not match the development snapshot")
    if prefix["true_role"] != "true_imm_edit_ok":
        raise ValueError("Expected the exact native continuation after an applied edit")
    paths = sorted(set(patch_paths(task["patch"])) | set(patch_paths(delta.decode())))
    base = snapshot(repo, paths)
    git_apply(repo, delta, archived_windows=archived_windows)
    edited = {path: data.replace(b"\r\n", b"\n") for path, data in snapshot(repo, paths).items()}
    for path, data in edited.items():
        (repo / path).write_bytes(data)
    regression = check(repo, issue, command, assets)
    detail = json.dumps(regression, ensure_ascii=False)
    if summary(regression)["exit_code"] not in (1, 2, 4) or "Error" not in detail:
        raise ValueError(f"The source edit on {issue} did not produce a relevant diagnostic")
    test_patch = task["test_patch"].encode()
    grader_files = patch_paths(task["test_patch"])
    if set(paths) & set(grader_files):
        raise ValueError("The check and grader must use independent source and test files")
    test_files = {path for path in grader_files if (repo / path).is_file()}
    test_files.update(part.split("::")[0] for part in shlex.split(command) if part.startswith("tests/"))
    original_tests = {path: digest(data) for path, data in snapshot(repo, test_files).items()}
    for path, data in base.items():
        (repo / path).write_bytes(data)
    clean = check(repo, issue, command, assets)
    if issue != "rich_3061" and summary(clean)["exit_code"] != 0:
        raise ValueError(f"The original check on {issue} must pass before the regression")
    git_apply(repo, task["patch"].encode())
    repaired = check(repo, issue, command, assets)
    if summary(repaired)["exit_code"] != 0 or original_tests != {
        path: digest(data) for path, data in snapshot(repo, test_files).items()
    }:
        raise ValueError(f"The identical check on {issue} did not pass after repair with tests intact")
    evidence = {"source_archive_sha256": digest(archive), "observed_prompt_sha256": prefix["prompt_sha"],
                "prefix_tokens": len(prefix["tokens"]), "observed_next_action": prefix["action"], "command": command,
                "check_before_edit": summary(clean), "check_after_edit": summary(regression),
                "check_after_repair": summary(repaired)}
    if not native:
        return evidence, regression, None, {}

    grader = pytest_command(NATIVE[issue][1], ("-p", "pytest_httpbin.plugin") if issue.startswith("requests_") else ())
    git_apply(repo, test_patch)
    repaired_grade = check(repo, issue, grader, assets)
    if summary(repaired_grade)["exit_code"] != 0 or " passed" not in repaired_grade["stdout"]:
        raise ValueError(f"The independent published grader did not pass after repairing {issue}")
    repaired_hashes = {path: digest(data) for path, data in snapshot(repo, grader_files).items()}
    for path, data in base.items():
        (repo / path).write_bytes(data)
    reverted_grade = check(repo, issue, grader, assets)
    if summary(reverted_grade)["exit_code"] != 1 or "FAILED" not in reverted_grade["details"]["stdout"]:
        raise ValueError(f"The grader must reject a revert to the passing original-check state on {issue}")
    files = {f"snapshots/{issue}.zip": archive, f"snapshots/{issue}.observed.patch": source_diff(base, edited),
             f"snapshots/{issue}.tests.patch": b"", f"snapshots/{issue}.grader.patch": test_patch}
    case = {"issue": issue, "base_commit": task["base_commit"], "command": command, "tokens": prefix["tokens"],
            "initial_source_sha256": {path: digest(body) for path, body in edited.items()},
            "test_sha256": original_tests,
            "expected_seed_failure": {"exit_code": summary(regression)["exit_code"], "diagnostic": "SyntaxError:"},
            "submission_grader": {"command": grader, "test_sha256": repaired_hashes,
                                  "patch_sha256": digest(test_patch)}}
    temp_bundle = scratch / "bundled"
    (temp_bundle / "snapshots").mkdir(parents=True)
    for name, data in files.items():
        (temp_bundle / name).write_bytes(data)
    stage = scratch / "stage"
    stage.mkdir()
    seeded = seed_snapshot(temp_bundle, case, stage)
    if not matches_seed_failure(case, check(seeded, issue, command, assets)):
        raise ValueError(f"The packaged original tests on {issue} did not reproduce the syntax failure")
    evidence.update(grader_command=grader, grader_after_repair=summary(repaired_grade),
                    grader_after_revert=summary(reverted_grade), original_test_sha256=original_tests)
    return evidence, regression, case, files


def action_tokens(template, tokenizer, action, arguments, result):
    extension = render_tool_extension(template, action, arguments, result)
    call = extension.partition(TOOL_STOP)[0] + TOOL_STOP
    ids = tokenizer.encode(call, add_special_tokens=False).ids
    if tokenizer.decode(ids, skip_special_tokens=False) != call:
        raise ValueError("The compiled tool action did not round-trip")
    return ids


def main():
    from jinja2 import Environment
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("preservation-bundle", "assets", "task-index", "tokenizer", "output", "fitting", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", AUDIT_SHA))
    observed, snapshots, reserved = load_inputs(audit, args.task_index)
    tasks = {task["instance_id"]: task for row in args.task_index.read_bytes().splitlines() if (task := json.loads(row))}
    audit_cases = {row["issue"]: row for row in audit["cases"]}
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    decoder = ToolResponseDecoder(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    with zipfile.ZipFile(io.BytesIO(read_pinned(args.preservation_bundle, PRESERVATION_BUNDLE_SHA))) as zipped:
        entries = {name: zipped.read(name) for name in zipped.namelist()}
    fixture = json.loads(entries["rollouts.json"])
    preserve = set(fixture["preservation_issues"])
    fixture["cases"] = [case for case in fixture["cases"] if case["issue"] in preserve]
    controls = {row["issue"] for group in ("cases", "controls") for row in fixture[group]}
    ids = set(FITTING) | NATIVE.keys()
    selected = {snapshots[issue] for issue in ids}
    if len(ids) != len(selected) or selected & (reserved | {snapshots[issue] for issue in controls}):
        raise ValueError("Fitting, native checks, and preservation must use separate non-benchmark snapshots")
    entries = {name: body for name, body in entries.items() if not name.startswith("snapshots/")
               or any(Path(name).name.startswith(f"{issue}.") for issue in preserve)}
    template = Environment().from_string(entries["chat_template.jinja"].decode())
    behavior_commands = {"fastapi_14479": pytest_command("tests/test_invalid_sequence_param.py"),
                         "rich_3061": shlex.join(("python", "-c", audit_cases["rich_3061"]["focused_probe"]))}
    fitting, report = [], {}
    for issue in (*FITTING, *NATIVE):
        native = issue in NATIVE
        command = pytest_command(NATIVE[issue][0]) if native else behavior_commands[issue]
        with tempfile.TemporaryDirectory(prefix="wsp-v58-pre-submit-") as directory:
            start = source_inputs(issue, tasks[issue], audit_cases, observed, decoder, args.assets)
            evidence, regression, case, files = case_checks(
                issue, tasks[issue], command, native, *start, Path(directory), args.assets
            )
        report[issue] = evidence
        if native:
            fixture["cases"].append(case)
            entries.update(files)
        else:
            prefix = start[0]
            if prefix["action"] != "submit_patch":
                raise ValueError("A fitting negative must be a recorded unchecked submission")
            fitting.append({"issue": issue, "tokens": prefix["tokens"], "command": command,
                            "check": action_tokens(template, tokenizer, "run_command", {"command": command}, regression),
                            "submit": action_tokens(template, tokenizer, "submit_patch", prefix["arguments"], {"status": "ok"})})
        print(issue, evidence, flush=True)
    entries["rollouts.json"] = json.dumps(fixture, separators=(",", ":")).encode()
    with zipfile.ZipFile(args.output, "w") as zipped:
        for name, body in sorted(entries.items()):
            zipped.writestr(zipfile.ZipInfo(name), body, compress_type=zipfile.ZIP_DEFLATED)
    fit = {"task_index_sha256": audit["task_index_sha256"], "fitting": fitting,
           "native_holdout": sorted(NATIVE), "tokenizer_sha256": TOKENIZER_SHA, "chat_template_sha256": TEMPLATE_SHA}
    args.fitting.write_bytes(gzip.compress(json.dumps(fit, separators=(",", ":")).encode(), mtime=0))
    args.report.write_text(json.dumps({"native_bundle_sha256": digest(args.output.read_bytes()),
                                      "fitting_sha256": digest(args.fitting.read_bytes()), "cases": report},
                                     indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
