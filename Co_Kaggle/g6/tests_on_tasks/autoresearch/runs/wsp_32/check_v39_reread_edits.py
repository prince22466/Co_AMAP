"""Check replayed edits on the exact development source and rerun the relevant checks."""

import argparse
import gzip
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

from audit_replay_failure_evidence import ToolResponseDecoder
from build_v38_feedback_replays import HERE, digest, load_inputs, observed_diff, original_edit_checkout, read_pinned
from build_v39_reread_replays import V38, WHEEL_SHA, load_matcher
from remote_v31_dispatch_replays import CHAMPION_SHA


REGRESSION_ARGS = {
    "fastapi_14479": ("tests/test_invalid_sequence_param.py",),
    "fastapi_14794": ("tests/test_response_dependency.py",),
    "rich_3061": ("tests/test_text.py::test_tabs_to_spaces_spans", "tests/test_text.py::test_extend_style"),
}


def run_check(repo, arguments, dependencies, snapshots):
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC")
           if key in os.environ}
    env.update(PYTHONPATH=os.pathsep.join((str(repo), str(dependencies))), PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    result = subprocess.run([sys.executable, *arguments], cwd=repo, env=env, capture_output=True,
                            encoding="utf-8", errors="replace", timeout=90)
    tail = (result.stdout + "\n" + result.stderr).strip().replace(str(repo), "[snapshot]")
    return {"exit_code": result.returncode, "output_tail": tail.replace(str(snapshots), "[temp]")[-1800:]}


def evaluate_edit(action, case, probe, delta, task, snapshots, match):
    issue = case["issue"]
    source = case["changed_file"]
    args = action["arguments"]
    if str(PurePosixPath(args.get("filepath", ""))) != source:
        return {"status": "different_file"}
    old, new = args.get("old_string"), args.get("new_string")
    if not old or new is None:
        return {"status": "incomplete_edit"}
    archive = snapshots / f"wsp32-v37-{issue}" / "source.zip"
    archive_sha = case.get("source_archive_sha256") or digest(archive.read_bytes())
    with original_edit_checkout(case, delta, snapshots, archive_sha) as repo:
        edited_source = repo / source
        content = edited_source.read_text(encoding="utf-8")
        fixed = match(content, old, new, False)
        if fixed != match(content, old, new, True):
            return {"status": "ambiguous_allow_multiple_argument", "source_archive_sha256": archive_sha}
        if fixed.error_message or fixed.new_content == content:
            return {"status": "no_replacement", "matcher_error": fixed.error_message,
                    "source_archive_sha256": archive_sha}
        edited_source.write_bytes(fixed.new_content.encode("utf-8"))
        dependencies = snapshots / ("wsp32-v36-pytest-diagnostics/packages" if issue.startswith("rich_")
                                    else "wsp32-v37-fastapi-deps")
        command = shlex.split(probe["command"])
        if command[0] != "python":
            raise ValueError("Expected the audited Python probe")
        rerun = run_check(repo, command[1:], dependencies, snapshots)
        report = {"status": "applied", "strategy": fixed.strategy, "source_archive_sha256": archive_sha,
                  "rerun_command": probe["command"], "original_check": rerun,
                  "new_source_sha256": digest(edited_source.read_bytes())}
        if rerun["exit_code"] != 0:
            return report
        regression = repo.parent / "v39-development-regression.patch"
        patch = task["test_patch"].encode("utf-8")
        regression.write_bytes(patch if patch.endswith(b"\n") else patch + b"\n")
        subprocess.run(["git", "apply", str(regression)], cwd=repo, check=True)
        command = ["-m", "pytest", "-q", "-o", "addopts=", *REGRESSION_ARGS[issue]]
        report["development_regression"] = run_check(repo, command, dependencies, snapshots)
        return report


def matched_visible_source(action, row, decoder, match):
    tokens = row["tokens"]
    at = max(i for i, token in enumerate(tokens) if token == decoder.start)
    end = tokens.index(decoder.stop, at + 1)
    payload = decoder.decode(tokens[at + 1:end])
    prefix, suffix = 'response:read_file{value:<|"|>', '<|"|>}'
    if not payload.startswith(prefix) or not payload.endswith(suffix):
        raise ValueError("Expected the current source response")
    visible = json.loads(payload[len(prefix):-len(suffix)])
    args = action["arguments"]
    if (str(PurePosixPath(args.get("filepath", ""))) != visible["filepath"]
            or not args.get("old_string") or args.get("new_string") is None):
        return False
    attempted = match(visible["content"], args["old_string"], args["new_string"], False)
    return bool(attempted.occurrences and not attempted.error_message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--task-index", "--tokenizer", "--snapshots", "--edit-wheel", "--run-dir"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    native_path = args.run_dir / "native_summary.json"
    native_data = native_path.read_bytes()
    native = json.loads(native_data)
    if native["adapter_sha256"] != CHAMPION_SHA or len(native["recorded_actions"]) != 2:
        raise ValueError("Expected two champion replays")
    data = read_pinned(args.run_dir / "fixtures.json.gz", native["fixture_sha256"])
    fixtures = json.loads(gzip.decompress(data))
    prior = json.loads(gzip.decompress(read_pinned(V38 / "fixtures.json.gz", fixtures["prior_fixture_sha256"])))
    audit = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", prior["audit_sha256"]))
    by_prompt, _, _ = load_inputs(audit, args.task_index)
    tasks = {r["instance_id"]: r for r in map(json.loads, args.task_index.read_bytes().splitlines())}
    cases = {c["issue"]: c for c in audit["cases"]}
    probes = {p["issue"]: p for p in prior["checks"]}
    decoder = ToolResponseDecoder(args.tokenizer)
    match = load_matcher(args.edit_wheel)
    fixture_rows = {(row["issue"], row["arm"]): row for row in fixtures["rows"]}
    expected = set(fixture_rows)
    cache, reports = {}, []
    for number, run in enumerate(native["recorded_actions"], start=1):
        if {(row["issue"], row["arm"]) for row in run} != expected or len(run) != len(expected):
            raise ValueError("Replay rows differ from the fixture")
        for action in run:
            issue, arm = action["issue"], action["arm"]
            if arm.startswith("control_"):
                continue
            detail = {"status": "no_source_edit"}
            if action["action"] == "edit_file":
                key = issue, json.dumps(action["arguments"], sort_keys=True)
                if key not in cache:
                    case = cases[issue]
                    delta = observed_diff(by_prompt[case["replay_prompt_sha256"]], decoder, case)
                    cache[key] = evaluate_edit(action, case, probes[issue], delta, tasks[issue], args.snapshots, match)
                detail = cache[key]
                if arm == "current_source":
                    matched = matched_visible_source(action, fixture_rows[issue, arm], decoder, match)
                    detail = dict(detail, matched_in_visible_source=matched)
            reports.append({"issue": issue, "arm": arm, "repeat": number, "action": action["action"], **detail})
    result = {"native_summary_sha256": digest(native_data), "edit_engine_sha256": WHEEL_SHA, "attempts": reports}
    (args.run_dir / "repair_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{k: r[k] for k in ("issue", "arm", "repeat", "action", "status")} for r in reports]))


if __name__ == "__main__":
    main()
