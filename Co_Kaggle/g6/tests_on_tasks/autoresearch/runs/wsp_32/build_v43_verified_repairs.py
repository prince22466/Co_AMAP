"""Build development repair demonstrations from executed failure-to-pass sequences."""

import argparse
import gzip
import json
import os
import shlex
import subprocess
import sys
import tempfile
import zipfile
from difflib import SequenceMatcher, unified_diff
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA, ToolResponseDecoder
from build_v38_feedback_replays import (
    HERE, RESPONSE_PREFIX, RESPONSE_SUFFIX, TEMPLATE_SHA, digest, load_inputs, observed_diff, read_pinned,
)
from build_v39_reread_replays import WHEEL_SHA, append_tool, load_matcher
from event_funnel_analyzer import COMMAND_OUTPUT_LIMIT


AUDIT_SHA = "835c35043760293fa02967718e308a59f6db2f23a308040aa95027c2647d714e"
FASTAPI_14479_SOURCE_SHA = "fc3919c027b74c8754eb5fc879f5a7ad7f289d6f3bdd280553a0de844f5f4930"
TESTS = {
    "fastapi_14794": ("tests/test_response_dependency.py",),
    "fastapi_14479": ("tests/test_invalid_sequence_param.py",),
    "rich_3061": ("tests/test_text.py::test_tabs_to_spaces_spans", "tests/test_text.py::test_extend_style"),
    "requests_6589": ("tests/test_requests.py::TestRequests::test_content_length_for_string_data_counts_bytes",),
    "rich_3675": ("tests/test_console.py::test_tty_compatible",),
}
VALIDATION_ARCHIVES = {
    "requests_6589": "b5db230341626f0555867923af33973637943a249d9be7d15ff9c8a2e8ef7848",
    "rich_3675": "1eb5066bce0719166b3e78ca9dd4a3127d30b435104332d7b15a6ffe380bcb52",
}


def git_apply(repo, patch, *, archived_windows=False):
    data = patch if patch.endswith(b"\n") else patch + b"\n"
    config = ["-c", "core.autocrlf=true"] if archived_windows else ["-c", "core.autocrlf=false", "-c", "core.eol=lf"]
    result = subprocess.run(["git", *config, "apply", "-"], cwd=repo, input=data, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())


def patch_paths(patch):
    paths = sorted({line.removeprefix("+++ b/") for line in patch.splitlines() if line.startswith("+++ b/")})
    if not paths or any(Path(path).is_absolute() or ".." in Path(path).parts for path in paths):
        raise ValueError("Expected relative paths from the published development patch")
    return paths


def pytest_args(issue):
    plugins = ("-p", "pytest_httpbin.plugin") if issue.startswith("requests_") else ()
    return ("-m", "pytest", "-q", "-x", "-o", "addopts=", *plugins, *TESTS[issue])


def pytest_result(repo, issue, arguments, assets):
    dependencies = {
        "fastapi": ("wsp32-v37-fastapi-deps",),
        "rich": ("wsp32-v36-pytest-diagnostics/packages",),
        "requests": ("wsp32-v37-httpbin-compat", "wsp32-v37-httpbin-flasgger", "wsp32-v37-request-deps"),
    }[issue.split("_", 1)[0]]
    pythonpath = (repo / "src", repo, *(assets / name for name in dependencies))
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC")
           if key in os.environ}
    env.update(PYTHONPATH=os.pathsep.join(map(str, pythonpath)), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run([sys.executable, *arguments], cwd=repo, env=env, capture_output=True,
                               encoding="utf-8", errors="replace", timeout=95)
    stdout, stderr = (text.replace(str(repo), "/workspace").replace(str(assets), "/deps")
                      for text in (completed.stdout, completed.stderr))
    ec = completed.returncode
    body = {"exit_code": ec, "stdout": stdout[-COMMAND_OUTPUT_LIMIT:], "stderr": stderr[-COMMAND_OUTPUT_LIMIT:]}
    if ec:
        return {"status": "error", "error_type": "CommandError", "error_message": (stdout + "\n" + stderr).strip()[-1800:],
                "details": body}
    return dict(body, status="ok")


def reference_steps(before, after, filepath, match):
    """Express a verified source-only diff as exact, non-overlapping edit_file actions."""
    left, right = before.splitlines(keepends=True), after.splitlines(keepends=True)
    groups = list(SequenceMatcher(None, left, right, autojunk=False).get_grouped_opcodes(n=3))
    working = before
    for group in reversed(groups):
        start, stop = group[0][1], group[-1][2]
        old = "".join(left[start:stop])
        new = "".join(right[group[0][3]:group[-1][4]])
        if not old or len(old) > COMMAND_OUTPUT_LIMIT:
            raise ValueError(f"{filepath} change lacks a complete visible source anchor")
        outcome = match(working, old, new, False)
        if outcome.error_message or outcome.occurrences != 1 or outcome.strategy != "exact":
            raise ValueError(f"Could not reproduce the exact source replacement in {filepath}")
        diff = "".join(unified_diff(working.splitlines(keepends=True), outcome.new_content.splitlines(keepends=True),
                                    fromfile=f"a/{filepath}", tofile=f"b/{filepath}"))
        if len(diff) > COMMAND_OUTPUT_LIMIT:
            raise ValueError("Reference edit exceeds the tool feedback limit")
        lines = working.splitlines(keepends=True)
        content = "".join(lines[start:stop])
        if content != old:
            raise ValueError("Read window does not contain the exact replacement anchor")
        read_args = dict(filepath=filepath, start_line=start + 1, end_line=stop)
        read_reply = dict(status="ok", **read_args, content=content, total_lines=len(lines), is_truncated=False)
        edit_args = dict(filepath=filepath, old_string=old, new_string=new, allow_multiple=False)
        edit_reply = dict(status="ok", filepath=filepath, occurrences=1, strategy="exact", diff=diff, is_truncated=False)
        yield read_args, read_reply, edit_args, edit_reply
        working = outcome.new_content
    if working != after:
        raise ValueError(f"Applying the edit sequence did not reproduce {filepath}")


def heldout_start(observed, issue, path, decoder):
    candidates = [r for r in observed.values()
                  if r["issue"] == issue and r["action"] == "edit_file" and r["filepath"] == path
                  and r["outcome_status"] == "ok"]
    if not candidates:
        raise ValueError(f"Could not identify a genuine before-edit read for {issue}")
    edit = min(candidates, key=lambda r: len(r["tokens"]))
    text = decoder.decode(edit["tokens"])
    if not text.endswith("<tool_response|>") or "response:edit_file{" in text or "response:write_file{" in text:
        raise ValueError(f"The observed {issue} prefix already contains a file mutation")
    count = len(edit["tokens"])
    next_rows = [row for row in observed.values() if row["issue"] == issue
                 and row["tokens"][:count] == edit["tokens"] and row["tokens"][count:].count(decoder.start) == 1]
    if len(next_rows) != 1:
        raise ValueError("Expected one exact native continuation after the first edit")
    following, = next_rows
    tokens = following["tokens"]
    start = tokens.index(decoder.start, count)
    stop = tokens.index(decoder.stop, start + 1)
    payload = decoder.decode(tokens[start + 1:stop])
    if not payload.startswith(RESPONSE_PREFIX) or not payload.endswith(RESPONSE_SUFFIX):
        raise ValueError("The retained tool response is not an edit result")
    result = json.loads(payload[len(RESPONSE_PREFIX):-len(RESPONSE_SUFFIX)])
    if result["status"] != "ok" or result["filepath"] != path or result["is_truncated"]:
        raise ValueError("The retained edit diff is incomplete")
    return following, result["diff"].encode(), edit


def make_episode(task, fitting_case, heldout_edit, archive_path, archive_sha, prefix, delta, assets, append, match):
    issue = task["instance_id"]
    paths, tests = (patch_paths(task[key]) for key in ("patch", "test_patch"))
    if set(tests) & set(paths):
        raise ValueError("Development test and source patches overlap")
    with tempfile.TemporaryDirectory(prefix="wsp32-v43-repair-") as directory:
        with zipfile.ZipFile(archive_path) as z:
            z.extractall(directory)
        repo, = Path(directory).iterdir()
        if not repo.name.endswith(task["base_commit"]):
            raise ValueError(f"Archived source identifies the wrong snapshot for {issue}")
        before = {path: (repo / path).read_bytes() for path in paths}
        reference = task["patch"].encode()
        git_apply(repo, reference)
        after = {path: (repo / path).read_bytes() for path in paths}
        for path, data in before.items():
            (repo / path).write_bytes(data)
        git_apply(repo, task["test_patch"].encode())
        test_sha = {path: digest((repo / path).read_bytes()) for path in tests}
        if not set(patch_paths(delta.decode())) <= set(paths):
            raise ValueError("Recorded edit would change files outside the development source patch")
        git_apply(repo, delta, archived_windows=fitting_case is not None)
        current = {p: (repo / p).read_bytes() for p in paths}
        if fitting_case is not None:
            observed_sha = next(c["source_sha256"] for c in fitting_case["checks"] if c["state"] == "observed_edit")
            if digest(current[fitting_case["changed_file"]]) != observed_sha:
                raise ValueError("The reconstituted edit differs from the recorded bad source")
        # The V37 byte fingerprints used the Windows checkout. Tool reads use Linux line endings.
        current = {p: data.replace(b"\r\n", b"\n") for p, data in current.items()}
        if heldout_edit is not None:
            edit = heldout_edit["arguments"]
            path = edit["filepath"]
            check = match(before[path].decode(), edit["old_string"], edit["new_string"], False)
            if check.error_message or check.occurrences != 1 or check.new_content.encode() != current[path]:
                raise ValueError("The retained tool diff did not reproduce the original model edit")
        for path, data in current.items():
            (repo / path).write_bytes(data)
        arguments = pytest_args(issue)
        command = shlex.join(("python", *arguments))
        failure = pytest_result(repo, issue, arguments, assets)
        diagnostic = failure.get("details", {})
        visible = (diagnostic.get("stdout", "") + "\n" + diagnostic.get("stderr", "")).replace("\\", "/")
        ec = diagnostic.get("exit_code")
        pytest_failure = ec in (1, 2) and any(sign in visible for sign in ("AssertionError", "SyntaxError", "Failed:", "FAILED "))
        conftest_syntax_failure = ec == 4 and "SyntaxError" in visible and any(p in visible for p in paths)
        if not pytest_failure and not conftest_syntax_failure:
            raise ValueError(f"{issue} did not supply a relevant visible test failure: {failure!r}")

        turns = []
        tokens, _ = append(prefix["tokens"], "run_command", {"command": command}, failure)
        for path in paths:
            for read, content, edit, response in reference_steps(current[path].decode(), after[path].decode(), path, match):
                next_tokens, call = append(tokens, "read_file", read, content)
                turns.append(dict(role="after_failed_test" if not turns else "after_intermediate_edit",
                                  action="read_file", tokens=tokens, action_tokens=call))
                tokens = next_tokens
                next_tokens, call = append(tokens, "edit_file", edit, response)
                turns.append(dict(role="after_current_source", action="edit_file", tokens=tokens, action_tokens=call))
                tokens = next_tokens
                actual = (repo / path).read_bytes().decode()
                applied = match(actual, edit["old_string"], edit["new_string"], False)
                if applied.error_message or applied.occurrences != 1 or applied.strategy != "exact":
                    raise ValueError(f"Could not execute the recorded edit for {issue}")
                (repo / path).write_bytes(applied.new_content.encode())
        if not turns or any((repo / p).read_bytes() != after[p] for p in paths):
            raise ValueError(f"Recorded actions did not produce the reference source for {issue}")
        if any(digest((repo / path).read_bytes()) != sha for path, sha in test_sha.items()):
            raise ValueError("The repair changed test content")
        success = pytest_result(repo, issue, arguments, assets)
        if success.get("exit_code") != 0 or " passed" not in success["stdout"]:
            raise ValueError(f"The identical pytest command did not pass after the repair: {success!r}")
        next_tokens, call = append(tokens, "run_command", {"command": command}, success)
        turns.append(dict(role="after_final_source_edit", action="run_command", tokens=tokens, action_tokens=call))
        _, call = append(next_tokens, "submit_patch", {}, {"status": "ok"})
        turns.append(dict(role="after_passing_rerun", action="submit_patch", tokens=next_tokens, action_tokens=call))
    maximum = max(len(x["tokens"]) for x in turns)
    if maximum > 32768:
        raise ValueError(f"{issue} demonstration would exceed the agent's context")
    return {"issue": issue, "repo": task["repo"], "base_commit": task["base_commit"],
            "split": "fit" if fitting_case else "validation", "initial_prompt_sha256": prefix["prompt_sha"],
            "starting_state": "observed_source_edit_after_which_pytest_fails",
            "observed_edit_diff_sha256": digest(delta),
            "observed_edit_prompt_sha256": heldout_edit["prompt_sha"] if heldout_edit else
            fitting_case["successful_edit_prompt_sha256"],
            "source_archive_sha256": archive_sha, "test_sha256": test_sha,
            "initial_source_sha256": {p: digest(data) for p, data in current.items()},
            "final_source_sha256": {p: digest(data) for p, data in after.items()},
            "command": command, "actual_failure": failure, "actual_success": success,
            "max_context_tokens": maximum, "turns": turns}


def build(args):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    source = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", AUDIT_SHA))
    observed, snapshots, excluded = load_inputs(source, args.task_index)
    tasks = {t["instance_id"]: t for t in map(json.loads, args.task_index.read_bytes().splitlines())}
    cases = {c["issue"]: c for c in source["cases"]}
    selected = {snapshots[issue] for issue in TESTS}
    if len(selected) != len(TESTS) or excluded & selected:
        raise ValueError("Development cases must use distinct, unreserved snapshots")
    decoder = ToolResponseDecoder(args.tokenizer)
    encoder = Tokenizer.from_file(str(args.tokenizer))
    template = Environment().from_string(read_pinned(args.chat_template, TEMPLATE_SHA).decode())
    match = load_matcher(args.edit_wheel)
    end = encoder.token_to_id("<tool_call|>")

    def append(tokens, name, arguments, reply):
        result = append_tool(tokens, template, encoder, name, arguments, reply)
        return result, result[len(tokens):result.index(end, len(tokens)) + 1]

    episodes = []
    for issue in TESTS:
        fitting = issue not in VALIDATION_ARCHIVES
        heldout_edit = None
        if fitting:
            case = cases[issue]
            archived_sha = FASTAPI_14479_SOURCE_SHA if issue == "fastapi_14479" else case["source_archive_sha256"]
            prefix = observed[case["replay_prompt_sha256"]]
            delta = observed_diff(prefix, decoder, case)
            directory = f"wsp32-v37-{issue}"
        else:
            case = None
            archived_sha = VALIDATION_ARCHIVES[issue]
            prefix, delta, heldout_edit = heldout_start(observed, issue, patch_paths(tasks[issue]["patch"])[0], decoder)
            directory = f"wsp32-v43-{issue}"
        archive = args.snapshots / directory / "source.zip"
        read_pinned(archive, archived_sha)
        result = make_episode(tasks[issue], case, heldout_edit, archive, archived_sha,
                              prefix, delta, args.snapshots, append, match)
        episodes.append(result)
        print(json.dumps({key: result[key] for key in ("issue", "split", "command", "max_context_tokens")} |
                         {"failure": result["actual_failure"]["details"]["exit_code"],
                          "success": result["actual_success"]["exit_code"], "turns": len(result["turns"])}), flush=True)
    return {"task_index_sha256": source["task_index_sha256"], "initial_audit_sha256": AUDIT_SHA,
            "tokenizer_sha256": TOKENIZER_SHA, "chat_template_sha256": TEMPLATE_SHA, "edit_engine_sha256": WHEEL_SHA,
            "provenance": "Observed starting prompts with scripted reference actions and executed development tests",
            "episodes": episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("task-index", "tokenizer", "chat-template", "edit-wheel", "snapshots", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    corpus = build(args)
    packed = gzip.compress(json.dumps(corpus, separators=(",", ":")).encode(), mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(packed)
    print(json.dumps({"sha256": digest(packed), "episodes": len(corpus["episodes"])}))


if __name__ == "__main__":
    main()
