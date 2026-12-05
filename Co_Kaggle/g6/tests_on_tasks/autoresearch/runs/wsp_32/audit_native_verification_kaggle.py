"""Verify official Kaggle grades and extract before/after check evidence."""

import argparse
import ast
import json
import os
import re
import shlex
import tempfile
from bisect import bisect_right
from pathlib import Path
from zipfile import ZipFile

from event_funnel_analyzer import DIRECT_PYTEST_RE, PYTEST_FAILURE_RE, PYTEST_PASS_RE, analyze_tool_trace, is_test_path
from generated_contract_verification import direct_passing_pytest
from native_tool_verification import ALREADY_APPLIED_EDIT, REPEATED_EDIT
from run_step5_and_step6 import QUICK_15_IDX, QUICK_30_EXTRA_IDX, get_task_ids
from stage_native_verification_kaggle import (
    APPROVED_PAYLOAD_SHA, CHAMPION, CHAMPION_SHA, FILES, KERNEL, TASK_SHA, digest, quick20_provenance,
    scored_notebook_fingerprint,
)


def tool_dict(result):
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            return {}
    return result if isinstance(result, dict) else {}


def tool_result(event):
    return tool_dict(event.get("result"))


def observed_verification_boundaries(tools):
    source_edit = submit_attempt = accepted_submit = None
    passing_pytest, whitespace = [], []
    for step, event in enumerate(tools, 1):
        name, result = event.get("tool_name"), tool_result(event)
        args = tool_dict(event.get("arguments"))
        if name in {"edit_file", "write_file"} and result.get("status") == "ok" and source_edit is None:
            path = args.get("filepath") or result.get("filepath")
            if path and not is_test_path(path):
                source_edit = step
        if name == "submit_patch":
            submit_attempt = submit_attempt or step
            if result.get("status") == "ok":
                accepted_submit = accepted_submit or step
        if name != "run_command" or source_edit is None or submit_attempt is not None:
            continue
        command = str(args.get("command") or result.get("command") or "").strip()
        if direct_passing_pytest(command, result):
            passing_pytest.append({"step": step, "command": command})
        elif command == "git diff --check" and result.get("status") == "ok":
            whitespace.append(step)
    return {"first_source_edit_step": source_edit, "first_submit_attempt_step": submit_attempt,
            "first_accepted_submit_step": accepted_submit, "passing_pytest_before_first_submit": passing_pytest,
            "whitespace_check_before_first_submit": whitespace}


def witnessed_preserving_test_repair(tools, graded_digest):
    if not graded_digest:
        return None
    saved = None
    witness = None
    edits = []
    passed_step = None
    for step, event in enumerate(tools, 1):
        name, result = event.get("tool_name"), tool_result(event)
        arguments = tool_dict(event.get("arguments"))
        if name == "run_command":
            command = (arguments.get("command") or "").strip()
            checkpoint = result.get("preservation_verification") or {}
            if (result.get("status") == "error" and checkpoint.get("status") == "passed"
                    and checkpoint.get("disposition") == "saved_preservation_checkpoint"
                    and checkpoint.get("patch_sha256") == graded_digest and checkpoint.get("test_file")):
                saved = step, command, checkpoint["test_file"]
                edits, passed_step = [], None
            elif saved and command == saved[1] and edits:
                passed_step = step if direct_passing_pytest(command, result) else None
        elif saved and name in {"edit_file", "write_file"} and result.get("status") == "ok":
            path = (arguments.get("filepath") or result.get("filepath") or "").replace("\\", "/")
            if path.removeprefix("./") == saved[2]:
                edits.append(step)
                passed_step = None
            elif not is_test_path(path):
                saved = None
                witness = None
        elif saved and passed_step is not None and name == "submit_patch" and result.get("status") == "ok":
            witness = {"checkpoint_step": saved[0], "test_file": saved[2], "test_edit_steps": edits.copy(),
                       "passing_rerun_step": passed_step, "accepted_submit_step": step, "patch_sha256": graded_digest}
    return witness


def retry_context(tools, requests):
    completed = sorted((row for row in requests if isinstance(row.get("input_tokens"), int)
                        and isinstance(row.get("end_observer_seconds"), (int, float))),
                       key=lambda row: row["end_observer_seconds"])
    ends = [row["end_observer_seconds"] for row in completed]
    recent_failures, linked = {}, {}
    failed_edits, repeats = 0, []
    for step, event in enumerate(tools, 1):
        name, result = event.get("tool_name"), tool_result(event)
        if name != "edit_file" or result.get("status") != "error":
            if name not in {"read_file", "get_status", "submit_patch"}:
                recent_failures.clear()
            continue
        failed_edits += 1
        args = tool_dict(event.get("arguments"))
        if not {"filepath", "old_string", "new_string"} <= args.keys():
            recent_failures.clear()
            continue
        key = json.dumps(args, sort_keys=True)
        if key in recent_failures:
            retry = {"step": step, "previous_attempt_step": recent_failures[key]}
            start = event.get("start_observer_seconds")
            position = bisect_right(ends, start) - 1 if isinstance(start, (int, float)) else -1
            if position >= 0:
                request = completed[position]
                linked[position] = request
                retry["preceding_input_tokens"] = request["input_tokens"]
            repeats.append(retry)
        recent_failures[key] = step

    return {"measured_model_requests": len(completed),
            "peak_input_tokens": max((row["input_tokens"] for row in completed), default=None),
            "failed_edits": failed_edits, "repeated_failed_edits": len(repeats),
            "retry_linked_model_requests": len(linked),
            "retry_linked_input_tokens": sum(row["input_tokens"] for row in linked.values()),
            "retries": repeats}


def compare_retry_context(before, after):
    if any(before[key] != after[key] for key in ("stage", "task_ids", "adapter_sha256", "checkout_imports",
                                                "requests_fixture_versions", "frozen_eval_cell_sha256")):
        raise ValueError("Compare context only on matching tasks, adapter and evaluator settings")
    left, right = (run["arms"]["issue_check"] for run in (before, after))
    if left["instruction_sha256"] != right["instruction_sha256"]:
        raise ValueError("Compare context only with the same instruction")
    return {issue: {label: {"resolved": arm["cases"][issue]["resolved"],
                            **arm["cases"][issue]["retry_context"]}
                    for label, arm in (("before", left), ("after", right))}
            for issue in before["task_ids"]}


_PYTHON = r"python(?:3(?:\.\d+)?)?"
_PROBE_PATH = r"/tmp/[\w.-]+\.py"
_HERE_DOC = r"['\"](?P<delimiter>[A-Z_][A-Z_0-9]*)['\"][ \t]*\n(?P<body>.+)\n(?P=delimiter)"
_DECLARE_PROBE = re.compile(
    rf"cat[ \t]*>[ \t]*(?P<path>{_PROBE_PATH})[ \t]*<<[ \t]*{_HERE_DOC}"
    rf"(?:\n(?:{_PYTHON})[ \t]+(?P=path))?",
    re.DOTALL,
)
_RUN_PROBE = re.compile(rf"{_PYTHON}[ \t]+(?P<path>{_PROBE_PATH})")
_INLINE_PROBE = re.compile(rf"{_PYTHON}[ \t]+-[ \t]+<<[ \t]*{_HERE_DOC}", re.DOTALL)


def has_assertion(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(node, ast.Assert) and not isinstance(node.test, ast.Constant) for node in ast.walk(tree))


def check_signature(command, scripts, exit_code):
    """Resolve only closed command forms and content-observed scratch files."""
    if DIRECT_PYTEST_RE.match(command) and not re.search(r"[;&|\r\n]", command):
        return "pytest", command
    declared = _DECLARE_PROBE.fullmatch(command)
    if declared:
        path, source = declared["path"], declared["body"]
        scripts.pop(path, None)
        if not has_assertion(source):
            return None
        signature = "scratch_assertion", path + "\0" + source
        executed = _RUN_PROBE.fullmatch(command.rsplit("\n", 1)[-1])
        if executed or exit_code == 0:
            scripts[path] = signature
        return signature if executed else None
    executed = _RUN_PROBE.fullmatch(command)
    if executed:
        return scripts.get(executed["path"])
    for path in tuple(scripts):
        if path in command:
            del scripts[path]

    heredoc = _INLINE_PROBE.fullmatch(command)
    if heredoc and has_assertion(heredoc["body"]):
        return "inline_assertion", command
    if re.match(rf"{_PYTHON}[ \t]+-c[ \t]+", command):
        try:
            arguments = shlex.split(command)
        except ValueError:
            return None
        if (len(arguments) == 3 and not re.search(r"[$`]", command)
                and command.rstrip().endswith(("'", '"')) and has_assertion(arguments[2])):
            return "inline_assertion", command
    return None


def witnessed_regression(tools):
    """Recognize an observed failing check, a source edit, and a passing rerun."""
    failures, passes = {}, {}
    scripts = {}
    changes = 0
    for step, event in enumerate(tools, 1):
        name = event.get("tool_name")
        args, result = tool_dict(event.get("arguments")), tool_result(event)
        status = result.get("status", event.get("status"))
        if name in {"edit_file", "write_file"} and status == "ok":
            path = args.get("filepath") or result.get("filepath")
            scripts.pop(path, None)
            if not path or is_test_path(path):
                failures.clear()
            else:
                changes += 1
            passes.clear()
        elif name == "run_command":
            command = (args.get("command") or result.get("command") or "").strip()
            detail = result.get("details")
            body = detail if isinstance(detail, dict) else result
            output = str(body.get("stdout") or "") + "\n" + str(body.get("stderr") or "")
            code = body.get("exit_code", body.get("returncode"))
            previous_scripts = scripts.copy()
            signature = check_signature(command, scripts, code)
            for path, previous in previous_scripts.items():
                if scripts.get(path) != previous:
                    passes.pop(previous, None)
            if signature is None:
                continue
            kind, check = signature
            if changes == 0 and code == 1 and PYTEST_FAILURE_RE.search(output):
                failures[signature] = step
            elif changes > 0 and signature in failures:
                if code == 0 and (kind != "pytest" or PYTEST_PASS_RE.search(output)):
                    passes[signature] = {"failed_step": failures[signature], "passed_step": step,
                                         "check_kind": kind, "command_sha256": digest(check.encode())}
                else:
                    passes.pop(signature, None)
        elif name == "submit_patch" and status == "ok":
            recent = max(passes.values(), key=lambda pair: pair["passed_step"], default=None)
            return (recent | {"submit_step": step}) if recent else None
    return None


def witnessed_guard_recovery(attempts, passing_status):
    failures = {}
    for row in attempts:
        status = row.get("status")
        identity = "qualified_public_check"
        if passing_status == "passed":
            diagnostic = row.get("diagnostic", "").replace("\\", "/")
            test = re.search(r"\b(tests/[\w./-]+\.py)(?=[:\s]|$)", diagnostic)
            if not test:
                continue
            identity = test[1]
        if status == "failed":
            failures[identity] = row["step"]
        elif status == passing_status and identity in failures:
            return {"failed_step": failures[identity], "passed_step": row["step"]}
    return None


def audit(directory):
    launch = json.loads((directory / "launch.json").read_text(encoding="utf-8-sig"))
    stage = launch.get("stage", "pilot")
    notebook = directory / "verification-harness.ipynb"
    contents = notebook.read_bytes() if notebook.is_file() else None
    notebook_sha = digest(contents) if contents is not None else None
    if notebook_sha is not None and notebook_sha != launch["notebook_sha256"]:
        raise ValueError("The archived notebook differs from the launch receipt")
    metadata = directory / "kernel-metadata.json"
    metadata_sha = digest(metadata.read_bytes()) if metadata.is_file() else None
    if "kernel_metadata_sha256" in launch and metadata_sha != launch["kernel_metadata_sha256"]:
        raise ValueError("The archived launch metadata differs from the launch receipt")
    report_path = directory / f"native_verification_{stage}.json"
    body = report_path.read_bytes()
    run = json.loads(body)
    frozen_cells = {key: launch.get(key) for key in ("frozen_eval_cell_sha256", "frozen_export_cell_sha256")}
    for key, expected in frozen_cells.items():
        if key in run and run[key] != expected:
            raise ValueError("The runtime evaluator differs from the frozen notebook cells")
    fingerprint = None
    if stage in {"quick15", "quick20", "quick30"} and contents is not None and all(key in run for key in frozen_cells):
        fingerprint = scored_notebook_fingerprint(contents, stage, launch["run_name"],
                                                  quick20_snapshots=launch.get("quick20_snapshots"))
    if "scored_notebook_fingerprint" in launch and fingerprint != launch["scored_notebook_fingerprint"]:
        raise ValueError("The scored notebook differs from the pinned candidate")
    if run["task_index_sha256"] != TASK_SHA or run["adapter_sha256"] != CHAMPION_SHA or launch["adapter_sha256"] != CHAMPION_SHA:
        raise ValueError("Unexpected task index or adapter")
    if launch.get("report_sha256", digest(body)) != digest(body):
        raise ValueError("The evaluation report differs from the receipt")
    if stage == "pilot":
        ids = list(launch["pilot_snapshots"])
        if run["pilot_snapshots"] != launch["pilot_snapshots"]:
            raise ValueError("The matched pilot snapshots differ from the launch")
    else:
        if stage == "quick20":
            snapshots = launch["quick20_snapshots"]
            ids = list(snapshots)
            if quick20_provenance(ids) != snapshots or run["pilot_snapshots"] != snapshots:
                raise ValueError("The QUICK_20 snapshots differ from the pinned cohort")
        else:
            indices = QUICK_15_IDX + (QUICK_30_EXTRA_IDX if stage == "quick30" else [])
            ids = get_task_ids(indices)
        if run["task_ids"] != ids or launch["run_name"] != run["run_name"] or stage != run["stage"]:
            raise ValueError("The scored result differs from the intended frozen run")
    expected_arms = {"control", "issue_check"} if stage == "pilot" else {"issue_check"}
    if set(run["arms"]) != expected_arms:
        raise ValueError("An expected evaluation arm is missing")
    if run.get("issue_check_sha256", {}) != launch.get("issue_check_sha256", {}):
        raise ValueError("Public issue checks differ from the launch")
    if run.get("requests_fixture_versions", []) != launch.get("requests_fixture_versions", []):
        raise ValueError("Requests fixture versions differ from the launch")
    if run.get("portable_test_fixture_versions", {}) != launch.get("portable_test_fixture_versions", {}):
        raise ValueError("Portable test fixture versions differ from the launch")
    if run.get("checkout_imports", False) != launch.get("checkout_imports", False):
        raise ValueError("The checkout import setting differs from the launch")
    if run.get("native_verification_sha256", {}) != launch.get("native_verification_sha256", {}):
        raise ValueError("The native verification code differs from the launch")
    if run.get("generated_issue_checks", False) != launch.get("generated_issue_checks", False):
        raise ValueError("The generated-check mode differs from the launch")
    if run.get("compact_edit_retries", False) != launch.get("compact_edit_retries", False):
        raise ValueError("The repeated-edit feedback mode differs from the launch")
    if run.get("preserve_existing_tests", False) != launch.get("preserve_existing_tests", False):
        raise ValueError("The existing-test verification mode differs from the launch")
    if run.get("issue_source_locations", False) != launch.get("issue_source_locations", False):
        raise ValueError("The public-issue source location mode differs from the launch")
    if run.get("compact_read_retries", False) != launch.get("compact_read_retries", False):
        raise ValueError("The repeated-read outline mode differs from the launch")
    if run.get("ground_generated_checks", False) != launch.get("ground_generated_checks", False):
        raise ValueError("The generated-check API grounding mode differs from the launch")
    if run.get("inline_issue_definitions", False) != launch.get("inline_issue_definitions", False):
        raise ValueError("The issue definition preview mode differs from the launch")
    if run.get("generated_issue_checks"):
        from generated_contract_verification import check_protocol

        if run.get("certificate_protocol") != check_protocol():
            raise ValueError("The runtime certificate protocol failed verification")
    if run.get("checkpoint_protocol") != launch.get("checkpoint_protocol"):
        raise ValueError("The checkpoint verification results differ from the launch")
    if run.get("checkpoint_protocol") is not None:
        from existing_test_verification import verify_checkpoint_protocol

        if run["checkpoint_protocol"] != verify_checkpoint_protocol():
            raise ValueError("The runtime checkpoint protocol failed verification")
    if run.get("preservation_checkpoint_protocol") != launch.get("preservation_checkpoint_protocol"):
        raise ValueError("The preservation-checkpoint verification differs from the launch")
    if run.get("preservation_checkpoint_protocol") is not None:
        from existing_test_verification import verify_preservation_checkpoint_protocol

        if run["preservation_checkpoint_protocol"] != verify_preservation_checkpoint_protocol():
            raise ValueError("The runtime preservation-checkpoint protocol failed verification")
    outcome = {}
    for arm, data in run["arms"].items():
        prompt_key = "candidate_instruction_sha256" if arm == "issue_check" else "control_instruction_sha256"
        instruction = launch[prompt_key]
        if data["instruction_sha256"] != instruction or data["attempted"] != len(ids):
            raise ValueError("Unexpected instruction or incomplete cohort")
        with ZipFile(directory / f"{arm}_diagnostics.zip") as archive:
            members = set(archive.namelist())
            root, = [path.removesuffix("run_manifest.json") for path in members if path.endswith("/run_manifest.json")]
            manifest = json.loads(archive.read(root + "run_manifest.json"))
            limits = manifest["effective_evaluation_limits"]
            if (manifest["task_ids"] != ids or manifest["submission"]["file_sha256"]["instruction.md"] != instruction
                    or (limits["max_time_minutes"], limits["max_tool_calls"], limits["max_turns"]) != (4, 40, 48)):
                raise ValueError("The evaluator manifest differs from the frozen settings")
            grader = [json.loads(line) for line in archive.read(root + "notebook_task_results.jsonl").splitlines()]
            if [row["instance_id"] for row in grader] != ids:
                raise ValueError("The independent grader did not report the whole intended cohort")
            details = {}
            for row in grader:
                issue = row["instance_id"]
                resolved = row.get("resolved") is True
                raw_path = root + f"raw_results/{issue}.json"
                raw = json.loads(archive.read(raw_path)) if raw_path in members else {}
                graded = isinstance(raw.get("resolved"), bool)
                if (resolved and not graded) or (graded and raw["resolved"] != resolved):
                    raise ValueError(f"The Kaggle summary differs from the independent grader on {issue}")
                tool_path = root + f"report/{issue}_tools.json"
                tools = json.loads(archive.read(tool_path)) if tool_path in members else []
                request_path = root + f"report/{issue}_requests.json"
                requests = json.loads(archive.read(request_path)) if request_path in members else []
                funnel = analyze_tool_trace(issue, tools, resolved, row)
                submit_attempts = [(step, tool_result(event)) for step, event in enumerate(tools, 1)
                                   if event.get("tool_name") == "submit_patch"]
                final_submit = next((checked for _, checked in reversed(submit_attempts)
                                     if checked.get("status") == "ok"), {})
                final_proof = final_submit.get("generated_verification", {})
                final_preservation = final_submit.get("preservation_verification", {})
                graded_patch = raw.get("agent_patch", "")
                graded_digest = digest(graded_patch.encode()) if graded_patch else None
                certified_digest = final_proof.get("patch_sha256") if final_proof.get("status") == "checked" else None
                if graded and certified_digest and certified_digest != graded_digest:
                    raise ValueError(f"The grader received a different patch than the certificate on {issue}")
                preserved = final_preservation.get("disposition") == "restored_preservation_checkpoint"
                if graded and preserved and final_preservation.get("patch_sha256") != graded_digest:
                    raise ValueError(f"The grader received a different preservation checkpoint on {issue}")
                guard_attempts = [{"step": step, "verdict": "passed"} if checked.get("issue_check")
                                  else {"step": step, "verdict": "failed",
                                        "diagnostic": checked.get("details", {}).get("diagnostic")}
                                  for step, checked in submit_attempts
                                  if checked.get("issue_check") or checked.get("error_type") == "IssueCheckFailed"]
                generated = []
                preservation = []
                edit_guard = []
                compacted_edits = []
                already_applied_edits = []
                static_exit_notices = []
                locations = []
                continuations = []
                previews = []
                compacted_reads = []
                for step, event in enumerate(tools, 1):
                    result = tool_result(event)
                    if observation := result.get("generated_verification"):
                        generated.append({"step": step, "tool": event["tool_name"], **observation})
                    if observation := result.get("preservation_verification"):
                        detail = {"step": step, "tool": event["tool_name"], **observation}
                        if excerpt := (result.get("details") or {}).get("source_context"):
                            detail["source_context"] = {key: excerpt[key] for key in
                                                        ("filepath", "start_line", "end_line", "exception_line")}
                        preservation.append(detail)
                    if observation := result.get("issue_source_locations"):
                        locations.append({"step": step, "locations": observation})
                    if observation := result.get("issue_definition_continuation"):
                        continuations.append({"step": step, **{key: observation[key] for key in ("symbol", "start_line", "end_line")}})
                    if observation := result.get("issue_definition_preview"):
                        previews.append({"step": step, "excerpt": observation.get("excerpt", "definition"),
                                         **{key: observation[key] for key in ("symbol", "start_line", "end_line")}})
                    if event.get("tool_name") == "read_file" and (outline := result.get("repeated_read_outline")):
                        compacted_reads.append({"step": step, "first_tool_call": outline["first_tool_call"],
                                                "consecutive_reads": outline["consecutive_reads"],
                                                "definitions": outline["definitions"]})
                    if event.get("tool_name") != "edit_file":
                        continue
                    if notice := result.get("source_control_flow"):
                        static_exit_notices.append({"step": step, **notice})
                    message = result.get("error_message", "")
                    if message.startswith("Candidate rejected before writing"):
                        edit_guard.append({"step": step, "reason": message.splitlines()[0]})
                    if message == REPEATED_EDIT:
                        compacted_edits.append(step)
                    if message == ALREADY_APPLIED_EDIT:
                        already_applied_edits.append(step)
                details[issue] = {"resolved": resolved, "independent_grade_returned": graded,
                                  "test_exit_code": row.get("test_exit_code"), "tools": len(tools),
                                  "mode": funnel["mode"], "before_after_check": witnessed_regression(tools),
                                  "post_edit_same_pytest_recheck": funnel["same_pytest_recheck"],
                                  "native_issue_gate": guard_attempts,
                                  "generated_verification": generated,
                                  "preservation_verification": preservation,
                                  "native_edit_gate": edit_guard,
                                  "compacted_edit_retries": compacted_edits,
                                  "already_applied_edit_retries": already_applied_edits,
                                  "static_exit_notices": static_exit_notices,
                                  "issue_source_locations": locations,
                                  "issue_definition_continuations": continuations,
                                  "issue_definition_previews": previews,
                                  "compacted_read_retries": compacted_reads,
                                  "retry_context": retry_context(tools, requests),
                                  "verification_boundaries": observed_verification_boundaries(tools),
                                  "graded_patch_sha256": graded_digest,
                                  "certified_patch_graded": bool(graded and certified_digest),
                                  "graded_checkpoint_restored": bool(graded and certified_digest and
                                                                      final_proof.get("disposition") == "restored_checkpoint"),
                                  "graded_preservation_checkpoint_restored": bool(graded and preserved),
                                  "stop_reason": row.get("stop_reason")}
                if resolved:
                    details[issue]["generated_guard_recovery"] = witnessed_guard_recovery(generated, "checked")
                    details[issue]["existing_test_guard_recovery"] = witnessed_guard_recovery(preservation, "passed")
                    details[issue]["preserving_test_repair"] = witnessed_preserving_test_repair(tools, graded_digest)
        passes = [issue for issue, detail in details.items() if detail["resolved"]]
        if passes != data["resolved_ids"] or len(passes) != data["solved"]:
            raise ValueError("The summary score differs from the official grader")
        outcome[arm] = {"resolved_ids": passes, "instruction_sha256": instruction, "cases": details}
    result = {"stage": stage, "run_name": run.get("run_name"), "adapter_sha256": CHAMPION_SHA, "task_ids": ids,
              "notebook_sha256": notebook_sha, "runtime_cells_verified": all(key in run for key in frozen_cells),
              "kernel_metadata_sha256": metadata_sha, "scored_notebook_fingerprint": fingerprint,
              "patch_digest_scope": "Agent patch received by the verifier, before its protected-file filtering.",
              **frozen_cells,
              "checkout_imports": run.get("checkout_imports", False),
              "native_verification_sha256": run.get("native_verification_sha256", {}),
              "generated_issue_checks": run.get("generated_issue_checks", False),
              "compact_edit_retries": run.get("compact_edit_retries", False),
              "preserve_existing_tests": run.get("preserve_existing_tests", False),
              "issue_source_locations": run.get("issue_source_locations", False),
              "compact_read_retries": run.get("compact_read_retries", False),
              "ground_generated_checks": run.get("ground_generated_checks", False),
              "inline_issue_definitions": run.get("inline_issue_definitions", False),
              "checkpoint_protocol": run.get("checkpoint_protocol"),
              "preservation_checkpoint_protocol": run.get("preservation_checkpoint_protocol"),
              "requests_fixture_versions": run.get("requests_fixture_versions", []),
              "portable_test_fixture_versions": run.get("portable_test_fixture_versions", {}),
              "report_sha256": digest(body), "arms": outcome}
    if stage == "pilot":
        control = set(outcome["control"]["resolved_ids"])
        candidate = set(outcome["issue_check"]["resolved_ids"])
        result["matched_grades"] = {"retained": sorted(control & candidate), "gained": sorted(candidate - control),
                                    "lost": sorted(control - candidate)}
    return result


def retain_exact_bytes(kept, name, body):
    target = kept / name
    with tempfile.TemporaryDirectory(dir=kept) as temporary:
        pending = Path(temporary) / name
        pending.write_bytes(body)
        try:
            os.link(pending, target)
        except FileExistsError:
            pass
    if digest(target.read_bytes()) != digest(body):
        raise ValueError(f"A different artifact already has the name {name}")
    return target


def retain_winner(directory, audit_result, kept):
    arm = audit_result["arms"]["issue_check"]
    solved = len(arm["resolved_ids"])
    if audit_result["stage"] != "quick15" or solved < 7:
        raise ValueError("Expected a verified winning QUICK_15 run")
    report = json.loads((directory / "native_verification_quick15.json").read_bytes())
    filename = f"submission_wsp_{report['run_name']}_{solved}of15_{CHAMPION_SHA[:12]}.zip"
    remote = report["winning_submission"]
    if remote["name"] != filename or Path(filename).name != filename:
        raise ValueError("Unexpected winning archive name")
    original = directory / filename
    body = original.read_bytes()
    if digest(body) != remote["sha256"]:
        raise ValueError("The downloaded winning submission differs from the evaluator receipt")
    weights = "adapters/wsp_r1/adapter_model.safetensors"
    configuration = "adapters/wsp_r1/adapter_config.json"
    members = (*FILES, weights, configuration)
    with ZipFile(original) as archive, ZipFile(CHAMPION) as champion:
        if len(archive.namelist()) != len(members) or set(archive.namelist()) != set(members):
            raise ValueError("The winning archive contains unexpected files")
        if (digest(archive.read(weights)) != CHAMPION_SHA
                or digest(archive.read("instruction.md")) != arm["instruction_sha256"]
                or any(archive.read(name) != champion.read(name) for name in ("agent.yaml", "eval_config.yaml", configuration))):
            raise ValueError("The archive differs from the evaluated candidate")
    kept.mkdir(parents=True, exist_ok=True)
    target = retain_exact_bytes(kept, filename, body)
    result = {"kept_zip": str(target), "kept_zip_sha256": remote["sha256"]}
    notebook_sha = audit_result["notebook_sha256"]
    if notebook_sha is None:
        return result
    notebook = (directory / "verification-harness.ipynb").read_bytes()
    if digest(notebook) != notebook_sha:
        raise ValueError("The winning notebook changed after the audit")
    notebook_name = Path(filename).stem + "-harness.ipynb"
    harness = retain_exact_bytes(kept, notebook_name, notebook)
    return result | {"kept_notebook": str(harness), "kept_notebook_sha256": notebook_sha}


def completed_run_identity(directory, audited):
    launch = json.loads((directory / "launch.json").read_bytes())
    pin = json.loads((directory / "remote_source_verification.json").read_bytes())
    version = launch.get("version")
    required_metadata = {"id", "is_private", "enable_gpu", "enable_internet", "dataset_sources",
                         "competition_sources", "model_sources", "machine_shape", "docker_image"}
    checks = pin.get("metadata_checks", {})
    if (type(version) is not int or version < 1 or launch.get("status") != "COMPLETE"
            or launch.get("kernel") != KERNEL or launch.get("payload_sha256") != APPROVED_PAYLOAD_SHA
            or launch.get("report_sha256") != audited["report_sha256"]):
        raise ValueError(f"Missing completed Kaggle run identity in {directory.name}")
    if (pin.get("kernel") != KERNEL or pin.get("version") != version or pin.get("code_cell_sources_match") is not True
            or pin.get("local_notebook_sha256") != audited["notebook_sha256"]
            or pin.get("scored_notebook_fingerprint") != audited["scored_notebook_fingerprint"]
            or any(checks.get(name) is not True for name in required_metadata)):
        raise ValueError(f"The scored notebook or settings do not match the readback from Kaggle v{version}")
    return {"kernel": KERNEL, "version": version, "stage": audited["stage"], "run_name": audited["run_name"],
            "notebook_sha256": audited["notebook_sha256"], "report_sha256": audited["report_sha256"]}


def confirm_target(first, repeat, quick30, kept):
    paths = (first, repeat, quick30)
    results = [audit(path) for path in paths]
    if [result["stage"] for result in results] != ["quick15", "quick15", "quick30"]:
        raise ValueError("Expected two QUICK_15 runs and one QUICK_30 confirmation")
    if len({result["run_name"] for result in results}) != 3:
        raise ValueError("Expected three independently named runs")
    identities = [completed_run_identity(path, result) for path, result in zip(paths, results, strict=True)]
    versions = [identity["version"] for identity in identities]
    if versions != sorted(set(versions)):
        raise ValueError("Expected three distinct Kaggle versions in launch order")
    arms = [result["arms"]["issue_check"] for result in results]
    if len({arm["instruction_sha256"] for arm in arms}) != 1:
        raise ValueError("The candidate instruction differs across runs")
    if len({(result["checkout_imports"], tuple(result["requests_fixture_versions"])) for result in results}) != 1:
        raise ValueError("The evaluator environment differs across runs")
    if (any(not result["notebook_sha256"] or not result["runtime_cells_verified"] for result in results)
            or len({(r["frozen_eval_cell_sha256"], r["frozen_export_cell_sha256"]) for r in results}) != 1):
        raise ValueError("The frozen evaluator cells or notebook receipts differ across runs")
    if (any(not r["scored_notebook_fingerprint"] or not r["kernel_metadata_sha256"] for r in results)
            or len({(r["scored_notebook_fingerprint"], r["kernel_metadata_sha256"]) for r in results}) != 1):
        raise ValueError("The scored notebook code or launch metadata differs across runs")
    if len({(result["generated_issue_checks"], result["compact_edit_retries"], result["preserve_existing_tests"],
             result["issue_source_locations"], result["compact_read_retries"],
             result["ground_generated_checks"], result["inline_issue_definitions"],
             tuple(sorted(result["native_verification_sha256"].items())))
            for result in results}) != 1:
        raise ValueError("The native verification code differs across runs")
    if any(not case["independent_grade_returned"] for arm in arms for case in arm["cases"].values()):
        raise ValueError("At least one task lacks an independent grader result")
    confirmed = set(arms[0]["resolved_ids"]) & set(arms[1]["resolved_ids"])
    if len(confirmed) < 7:
        raise ValueError(f"Only {len(confirmed)} QUICK_15 passes reproduced")
    local = retain_winner(first, results[0], kept)
    original_ids = set(results[0]["task_ids"])
    confirmation = set(arms[2]["resolved_ids"])
    return {"adapter_sha256": CHAMPION_SHA, "instruction_sha256": arms[0]["instruction_sha256"],
            "kaggle_runs": identities, "scored_notebook_fingerprint": results[0]["scored_notebook_fingerprint"],
            "reproduced_quick15_ids": sorted(confirmed), "quick30_original_ids": sorted(confirmation & original_ids),
            "quick30_additional_ids": sorted(confirmation - original_ids)} | local


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--keep", type=Path, help="Permanently retain a verified winning QUICK_15 archive.")
    parser.add_argument("--confirm", type=Path, nargs=2, metavar=("REPEAT", "QUICK30"))
    args = parser.parse_args()
    if args.confirm:
        if not args.keep:
            parser.error("--confirm requires --keep")
        result = confirm_target(args.directory, *args.confirm, args.keep)
    else:
        result = audit(args.directory)
        if args.keep:
            result.update(retain_winner(args.directory, result, args.keep))
        (args.directory / "verification_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
