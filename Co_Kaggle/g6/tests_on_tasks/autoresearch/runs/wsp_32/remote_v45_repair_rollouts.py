"""Run free tool continuations, exact source edits, and fixed pytest rechecks."""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from difflib import unified_diff
from pathlib import Path

from build_v38_feedback_replays import render_tool_extension
from build_v39_reread_replays import load_matcher
from remote_v31_dispatch_replays import CHAMPION_SHA, ROOT, make_engine, verify_adapter


SHAS = {"champion": CHAMPION_SHA,
        "candidate": "5eb08c953226864e5d3ce206a501606d9713180e6a827c52837458a9952216ab",
        "random": "f6da4b7bde32dd385f2f86f2b1f39d7f10901664be3c5509080b62a56714ee34"}
TOOL_START, TOOL_STOP, RESPONSE = "<|tool_call>", "<tool_call|>", "<|tool_response>"
CALL_RE = re.compile(r"^call:([a-z_]+)\{(.*)\}$", re.DOTALL)
ARG_RE = re.compile(r'\s*(\w+)\s*:\s*(?:<\|"\|>(.*?)<\|"\|>|(-?\d+|true|false|null))\s*(,|$)', re.DOTALL)
TOOL_LIMIT = 40
SECONDS_LIMIT = 240
MODEL_CONTEXT = 32768
OUTPUT_LIMIT = 5_000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse_call(text):
    if TOOL_START not in text or not text.endswith(TOOL_STOP):
        return None, {}
    call = CALL_RE.fullmatch(text.rsplit(TOOL_START, 1)[-1].removesuffix(TOOL_STOP))
    if call is None:
        return None, {}
    name, body = call.groups()
    args = {}
    while body.strip():
        entry = ARG_RE.match(body)
        if entry is None or entry[1] in args or (entry[4] == "," and not body[entry.end():].strip()):
            return None, {}
        args[entry[1]] = entry[2] if entry[2] is not None else json.loads(entry[3])
        body = body[entry.end():]
    return name, args


def append_result(tokens, template, tokenizer, action, args, result):
    extension = render_tool_extension(template, action, args, result)
    _, found, payload = extension.partition(RESPONSE)
    if not found:
        raise ValueError("Tool result did not serialize")
    return tokens + tokenizer.encode(found + payload, add_special_tokens=False)


def seed_snapshot(bundle, row, directory, *, before_edit=False):
    issue = row["issue"]
    archive = bundle / "snapshots" / f"{issue}.zip"
    with zipfile.ZipFile(archive) as z:
        z.extractall(directory)
    repo, = directory.iterdir()
    if not repo.name.endswith(row["base_commit"]):
        raise ValueError("The source snapshot does not match the pinned commit")
    for kind in ("tests", "observed"):
        if before_edit and kind == "observed":
            break
        patch = (bundle / "snapshots" / f"{issue}.{kind}.patch").read_bytes()
        if not patch:
            continue
        if not patch.endswith(b"\n"):
            patch += b"\n"
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"], input=patch, check=True, cwd=repo)
    hashes = row["test_sha256"] if before_edit else row["initial_source_sha256"] | row["test_sha256"]
    for path, sha in hashes.items():
        if digest((repo / path).read_bytes()) != sha:
            raise ValueError(f"The seeded {issue} snapshot differs from the CPU fixture at {path}")
    return repo


def pre_edit_tokens(tokens, tokenizer):
    """Retain the archived read-only history preceding the first edit."""
    start = tokenizer.convert_tokens_to_ids(TOOL_START)
    stop = tokenizer.convert_tokens_to_ids(TOOL_STOP)
    response_end = tokenizer.convert_tokens_to_ids("<tool_response|>")
    last_start = max(i for i, token in enumerate(tokens) if token == start)
    last_stop = tokens.index(stop, last_start + 1)
    text = tokenizer.decode(tokens[last_start:last_stop + 1], skip_special_tokens=False)
    action, _ = parse_call(text)
    prefix = tokens[:last_start]
    history = tokenizer.decode(prefix, skip_special_tokens=False)
    if (action != "edit_file" or not prefix or prefix[-1] != response_end
            or re.search(r"<\|tool_response>response:(?:edit_file|write_file)\{", history)):
        raise ValueError("Expected an archived first edit after an unchanged workspace read")
    return prefix


def failure(name, msg):
    return {"status": "error", "error_type": name, "error_message": msg}


def fixed_check(repo, command, deps, home, timeout=50):
    args = shlex.split(command)
    if args[:3] != ["python", "-m", "pytest"]:
        raise ValueError("Expected the fixed pytest command")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home), "PYTHONNOUSERSITE": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
           "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONPATH": os.pathsep.join(map(str, (repo / "src", repo, deps)))}
    try:
        proc = subprocess.run([sys.executable, *args[1:]], cwd=repo, env=env, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return failure("CommandTimeout", "The fixed pytest command timed out.")
    out, err = (s.replace(str(repo), "/workspace").replace(str(home), "/tmp/task")
                for s in (proc.stdout, proc.stderr))
    result = {"exit_code": proc.returncode, "stdout": out[-OUTPUT_LIMIT:], "stderr": err[-OUTPUT_LIMIT:]}
    if proc.returncode:
        return failure("CommandError", (out + "\n" + err).strip()[-1800:]) | {"details": result}
    return dict(result, status="ok")


def selects_fixed_check(command, fixed):
    if not isinstance(command, str):
        return False
    try:
        parts = shlex.split(command)
    except ValueError:
        return False
    if parts[:1] == ["pytest"]:
        args = parts[1:]
    elif parts[:3] in (["python", "-m", "pytest"], ["python3", "-m", "pytest"]):
        args = parts[3:]
    else:
        return False
    wanted = [part for part in shlex.split(fixed) if part.startswith("tests/")]
    kept = []
    while args:
        flag, *rest = args
        if flag in ("-q", "-x", "-v", "-vv", "--tb=no", "--tb=short", "--disable-warnings"):
            args = rest
        elif (flag, *rest[:1]) in (("-o", "addopts="), ("-p", "pytest_httpbin.plugin"), ("-r", "f")):
            args = rest[1:]
        else:
            kept.append(flag)
            args = rest
    return kept == wanted


def read_command_parts(command):
    if not isinstance(command, str):
        return None
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if words[:1] == ["ls"] and len(words) == 2 and not words[1].startswith("-"):
        return ("list", words[1], ())
    if words[:2] == ["sed", "-n"] and len(words) == 4:
        selection = re.fullmatch(r"([1-9]\d*)(?:,([1-9]\d*))?p", words[2])
        if selection:
            first = int(selection[1])
            last = int(selection[2] or selection[1])
            if first <= last:
                return ("slice", words[3], (first, min(last, first + 149)))
    if words[:1] not in (["grep"], ["rg"]) or len(words) < 3:
        return None
    flags, pattern, path = words[1:-2], words[-2], words[-1]
    accepted = []
    while flags:
        flag, *rest = flags
        if flag in ("-A", "-B", "-C") and rest and rest[0].isdigit() and int(rest[0]) <= 150:
            accepted.extend((flag, rest[0]))
            flags = rest[1:]
        elif re.fullmatch(r"-[rniFEH]+", flag):
            if options := flag[1:].replace("r", ""):
                accepted.append("-" + options)
            flags = rest
        elif flag == "--" and not rest:
            flags = []
        else:
            return None
    if not pattern or len(pattern) > 256 or "\n" in pattern:
        return None
    return ("grep", path, (*accepted, "--", pattern))


class Episode:
    def __init__(self, row, repo, home, deps, tokens, prefix_calls, match, *, verify_before_submit=False,
                 grounded_feedback=False, validate_python_edits=False, require_source_change=False):
        self.row, self.repo, self.home, self.deps = row, repo, home, deps
        self.tokens, self.prefix_calls, self.match = tokens, prefix_calls, match
        self.started = time.monotonic()
        self.finished = None
        self.events = []
        self.edits = 0
        self.passing_check = False
        self.end = None
        self.verifier = None
        self.grounded_feedback = grounded_feedback
        self.validate_python_edits = validate_python_edits
        self.require_source_change = require_source_change
        if verify_before_submit:
            from submission_verification import SubmissionVerifier

            self.verifier = SubmissionVerifier(repo, row["initial_source_sha256"], row["test_sha256"],
                                                grounded=grounded_feedback)

    def resolve(self, supplied):
        if not isinstance(supplied, str) or not supplied:
            return None
        prefix = "/workspace/"
        relative = supplied[len(prefix):] if supplied.startswith(prefix) else supplied
        path = (self.repo / relative).resolve()
        if not path.is_relative_to(self.repo.resolve()) or not path.is_file():
            return None
        return path

    def read_command(self, command):
        operation = read_command_parts(command)
        if operation is None:
            return None
        name, supplied, options = operation
        if name == "list":
            directory = (self.repo / supplied.removeprefix("/workspace/")).resolve()
            if not directory.is_relative_to(self.repo.resolve()) or not directory.is_dir():
                return failure("CommandError", "Directory is unavailable in this replay.")
            names = sorted(entry.name for entry in directory.iterdir() if not entry.name.startswith("."))
            return {"status": "ok", "exit_code": 0, "stdout": "\n".join(names)[:OUTPUT_LIMIT], "stderr": ""}
        path = self.resolve(supplied)
        if path is None or path.relative_to(self.repo).as_posix() in self.row["test_sha256"]:
            return failure("CommandError", "Source file is unavailable in this replay.")
        if name == "slice":
            first, last = options
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            return {"status": "ok", "exit_code": 0, "stdout": "".join(lines[first - 1:last])[:OUTPUT_LIMIT], "stderr": ""}
        try:
            result = subprocess.run(["grep", *options, path.relative_to(self.repo).as_posix()],
                                    cwd=self.repo, capture_output=True, encoding="utf-8", errors="replace", timeout=5)
        except subprocess.TimeoutExpired:
            return failure("CommandTimeout", "The fixed file search timed out.")
        logs = {"exit_code": result.returncode, "stdout": result.stdout[:OUTPUT_LIMIT],
                "stderr": result.stderr[:OUTPUT_LIMIT]}
        if result.returncode:
            return failure("CommandError", result.stderr[:OUTPUT_LIMIT] or "No matching lines.") | {"details": logs}
        return dict(logs, status="ok")

    def handle(self, action, args):
        if action == "submit_patch":
            if self.verifier is not None:
                if self.require_source_change and not self.handle("get_status", {})["changed_files"]:
                    return failure("VerificationRequired", "The workspace matches the starting source. "
                                   "Make the issue's requested change before submitting.")
                remaining = lambda: SECONDS_LIMIT - (time.monotonic() - self.started)
                command = self.row.get("verification_command", self.row["command"])
                accepted, evidence = self.verifier.verify(
                    lambda budget: fixed_check(self.repo, command, self.deps, self.home, timeout=min(50, budget)),
                    digest, remaining,
                )
                evidence["command"] = command
                if accepted:
                    self.end = "verified_submission"
                    return {"status": "ok", "verification": evidence}
                instruction = "Use the verification diagnostic to revise the patch before submitting."
                if evidence.get("current_source"):
                    instruction = "Use the exact current source in the diagnostic for your next edit."
                if evidence.get("reused_failed_check"):
                    instruction = "This exact source already failed. Apply a corrective edit before submitting again."
                return failure("VerificationRequired", instruction) | {"verification": evidence}
            self.end = "verified_repair" if self.edits and self.passing_check else "unverified_submit"
            return {"status": "ok"}
        if action == "get_status":
            return {"status": "ok", "changed_files": [
                p for p, sha in self.row["initial_source_sha256"].items() if digest((self.repo / p).read_bytes()) != sha
            ]}
        if action == "run_command":
            command = args.get("command")
            fixed = self.row["command"]
            verification_command = self.row.get("verification_command")
            if verification_command and selects_fixed_check(command, verification_command):
                fixed = verification_command
            if not selects_fixed_check(command, fixed):
                read = self.read_command(command)
                return read if read is not None else failure(
                    "CommandError", "Available test command for this replay: " + fixed)
            result = fixed_check(self.repo, fixed, self.deps, self.home)
            self.passing_check = result.get("exit_code") == 0 and " passed" in result["stdout"]
            return result
        if action not in ("read_file", "edit_file", "write_file"):
            return failure("ToolError", "This operation is unavailable in the repair replay.")
        path = self.resolve(args.get("filepath"))
        if path is None or path.relative_to(self.repo).as_posix() in self.row["test_sha256"]:
            return failure("FileReadError", "File is unavailable in this replay.")
        rel = path.relative_to(self.repo).as_posix()
        source = path.read_bytes().decode("utf-8", errors="replace")
        if action == "read_file":
            lines = source.splitlines()
            first, last = args.get("start_line", 1), args.get("end_line", len(lines))
            if type(first) is not int or type(last) is not int or not 1 <= first <= last or first > len(lines):
                return failure("FileReadError", "Invalid line bounds.")
            end = min(last, len(lines), first + 149)
            text = "\n".join(lines[first - 1:end])
            return {"status": "ok", "filepath": rel, "content": text[:OUTPUT_LIMIT],
                    "start_line": first, "end_line": end, "total_lines": len(lines),
                    "is_truncated": end < min(last, len(lines)) or len(text) > OUTPUT_LIMIT}
        if rel not in self.row["initial_source_sha256"]:
            return failure("FileEditError", "Edits are limited to the implicated source files.")
        if action == "write_file":
            updated = args.get("content")
            if not isinstance(updated, str) or not updated or len(updated) > 150_000 or updated == source:
                return failure("FileEditError", "Expected a complete, changed source file.")
            occurrences, strategy = 1, "write"
        else:
            old, new = args.get("old_string"), args.get("new_string")
            if not isinstance(old, str) or not old or not isinstance(new, str):
                return failure("FileEditError", "Expected old_string and new_string.")
            outcome = self.match(source, old, new, args.get("allow_multiple") is True)
            if outcome.error_message or outcome.new_content == source:
                error = failure("FileEditError", outcome.error_message or "No source changed.")
                if self.grounded_feedback:
                    from submission_verification import repair_context

                    if context := repair_context(rel, source, old):
                        error["current_source"] = context
                return error
            updated, occurrences, strategy = outcome.new_content, outcome.occurrences, outcome.strategy
        if self.validate_python_edits and path.suffix == ".py":
            try:
                compile(updated, rel, "exec")
            except SyntaxError as error:
                return failure(
                    "InvalidPythonEdit",
                    f"Candidate syntax error at line {error.lineno}: {error.msg}. "
                    "Read the current file and revise the replacement.",
                ) | {"filepath": rel, "candidate_line": (error.text or "").rstrip("\r\n")}
        self.edits += 1
        self.passing_check = False
        path.write_bytes(updated.encode("utf-8"))
        if self.verifier is not None:
            self.verifier.invalidate()
        diff = "".join(unified_diff(source.splitlines(keepends=True), updated.splitlines(keepends=True),
                                    fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        return {"status": "ok", "filepath": rel, "occurrences": occurrences, "strategy": strategy,
                "diff": diff[:OUTPUT_LIMIT], "is_truncated": len(diff) > OUTPUT_LIMIT}

    def check_limits(self):
        if self.prefix_calls + len(self.events) >= TOOL_LIMIT:
            self.end = "tool_limit"
        elif len(self.tokens) >= MODEL_CONTEXT:
            self.end = "context_limit"
        elif time.monotonic() - self.started >= SECONDS_LIMIT:
            self.end = "time_limit"
        if self.end and self.finished is None:
            self.finished = time.monotonic()

    def result(self):
        if self.end == "verified_submission" and self.verifier.certified != self.verifier.snapshot(digest):
            raise ValueError("The submitted source differs from the verified snapshot")
        for path, sha in self.row["test_sha256"].items():
            if digest((self.repo / path).read_bytes()) != sha:
                raise ValueError("A rollout changed the fixed tests")
        end_time = time.monotonic() if self.finished is None else self.finished
        return {"issue": self.row["issue"], "outcome": self.end, "events": self.events,
                "source_edits": self.edits, "passed_fixed_recheck": self.passing_check,
                "elapsed_seconds": round(end_time - self.started, 3)}


def generate(engine, params, tokenizer, adapter, rows):
    limits = []
    for prompt in rows:
        sampling = params.clone()
        sampling.max_tokens = min(sampling.max_tokens, MODEL_CONTEXT - len(prompt))
        if sampling.max_tokens <= 0:
            raise ValueError("Expected room for a model continuation")
        limits.append(sampling)
    outputs = engine.generate([{"prompt_token_ids": ids} for ids in rows], limits,
                              lora_request=adapter, use_tqdm=False)
    end = tokenizer.convert_tokens_to_ids(TOOL_STOP)
    for item in outputs:
        choice, = item.outputs
        tokens = list(choice.token_ids)
        if choice.stop_reason == end and (not tokens or tokens[-1] != end):
            tokens.append(end)
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        action, args = parse_call(text)
        yield tokens, text, action, args, str(choice.finish_reason)


def run_episodes(engine, params, tokenizer, adapter, template, ongoing):
    while active := [run for run in ongoing if not run.end]:
        for run in active:
            run.check_limits()
        active = [run for run in active if not run.end]
        if not active:
            break
        updates = list(generate(engine, params, tokenizer, adapter, [run.tokens for run in active]))
        decoded_at = time.monotonic()
        for run, (new, text, action, args, stopped) in zip(active, updates, strict=True):
            late = decoded_at - run.started >= SECONDS_LIMIT
            response = run.handle(action, args) if action is not None and not late else None
            run.events.append({"action": action, "arguments": args, "finish_reason": stopped, "response": response,
                               "generated_tokens": len(new), "text": text, "past_time_limit": late,
                               "fixed_pytest": action == "run_command" and
                               selects_fixed_check(args.get("command"), run.row["command"])})
            if late:
                run.end = "time_limit"
            elif action is None:
                run.end = "no_complete_tool"
            elif not run.end:
                run.tokens = append_result(run.tokens + new, template, tokenizer, action, args, response)
            if run.end and run.finished is None:
                run.finished = time.monotonic()
            print(json.dumps({"issue": run.row["issue"], "steps": len(run.events), "action": action,
                              "status": response.get("status") if response else None, "terminal": run.end}), flush=True)
    return [run.result() for run in ongoing]


def grade_submission(run, spec, patch, *, include_seeded=False):
    if not was_submitted(run, include_seeded):
        return None
    data = patch if patch.endswith(b"\n") else patch + b"\n"
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"], cwd=run.repo, input=data, check=True)
    if any(digest((run.repo / path).read_bytes()) != sha for path, sha in spec["test_sha256"].items()):
        raise ValueError("The development grader differs from the pinned test files")
    return fixed_check(run.repo, spec["command"], run.deps, run.home)


def was_submitted(run, include_seeded=False):
    return ((include_seeded or run.edits)
            and run.end in {"verified_repair", "unverified_submit", "verified_submission"})


def attach_behavioral_contract(case, workspace, source):
    path = "tests/test_wsp_public_contract.py"
    body = source.encode("utf-8")
    compile(body, path, "exec")
    with (workspace / path).open("xb") as probe:
        probe.write(body)
    return case | {"verification_command": case["command"] + " " + path,
                   "test_sha256": case["test_sha256"] | {path: digest(body)}}


def run_arm(engine, params, tokenizer, adapter, template, fixtures, trees, root, deps, match, seed, graders=None,
            *, verify_before_submit=False, include_seeded=False, grounded_feedback=False, validate_python_edits=False,
            behavioral_contracts=None):
    ongoing = []
    graders = graders or {}
    behavioral_contracts = behavioral_contracts or {}
    preservation_issues = set(fixtures.get("preservation_issues", ()))
    for case in fixtures["cases"]:
        home = root / case["issue"]
        home.mkdir()
        target = home / "workspace"
        shutil.copytree(trees[case["issue"]], target)
        if case["issue"] in behavioral_contracts:
            case = attach_behavioral_contract(case, target, behavioral_contracts[case["issue"]])
        ids = case["tokens"]
        if case["issue"] not in preservation_issues and case["issue"] not in graders:
            initial = seed[case["issue"]]
            initial_turn = render_tool_extension(template, "run_command", {"command": case["command"]}, initial)
            ids = ids + tokenizer.encode(initial_turn, add_special_tokens=False)
        ongoing.append(Episode(case, target, home, deps, ids,
                               ids.count(tokenizer.convert_tokens_to_ids(TOOL_START)), match,
                               verify_before_submit=verify_before_submit, grounded_feedback=grounded_feedback,
                               validate_python_edits=validate_python_edits, require_source_change=not include_seeded))
    episodes = run_episodes(engine, params, tokenizer, adapter, template, ongoing)
    for episode, run in zip(episodes, ongoing, strict=True):
        if episode["issue"] in preservation_issues:
            submitted_source = was_submitted(run, include_seeded)
            episode["preservation_grade"] = (
                fixed_check(run.repo, run.row["command"], run.deps, run.home) if submitted_source else None
            )
        if episode["issue"] in graders:
            episode["submission_grade"] = grade_submission(
                run, run.row["submission_grader"], graders[episode["issue"]], include_seeded=include_seeded,
            )
    controls = []
    if not fixtures["controls"]:
        return {"episodes": episodes, "controls": controls}
    for row, (_, text, action, args, stopped) in zip(
        fixtures["controls"], generate(engine, params, tokenizer, adapter, [r["tokens"] for r in fixtures["controls"]]),
        strict=True,
    ):
        controls.append(dict(issue=row["issue"], role=row["role"], action=action, arguments=args,
                             finish_reason=stopped, text=text))
    return {"episodes": episodes, "controls": controls}


def adapter_shas(manifest):
    if manifest is None:
        return SHAS
    values = json.loads(manifest.read_bytes())
    if (not isinstance(values, dict) or values.keys() != SHAS.keys() or values["champion"] != CHAMPION_SHA
            or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in values.values())
            or len(set(values.values())) != len(SHAS)):
        raise ValueError("Expected distinct pinned champion, candidate and random adapter digests")
    return {arm: values[arm] for arm in SHAS}


def matches_seed_failure(case, actual):
    diagnostic = actual.get("details", {})
    visible = diagnostic.get("stdout", "") + diagnostic.get("stderr", "")
    if "expected_seed_failure" in case:
        expected = case["expected_seed_failure"]
        return diagnostic.get("exit_code") == expected["exit_code"] and expected["diagnostic"] in visible
    return (diagnostic.get("exit_code") in (1, 2, 4)
            and any(marker in visible for marker in ("AssertionError", "SyntaxError")))


def main():
    from jinja2 import Environment
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("inputs", "adapters", "deps", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--adapter-manifest", type=Path)
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument("--verification-ab", action="store_true",
                             help="Compare the unchanged champion with and without the pre-submit verifier.")
    comparisons.add_argument("--verification-grounding-ab", action="store_true",
                             help="Compare plain and source-grounded verifier feedback on the same champion.")
    comparisons.add_argument("--verification-edit-ab", action="store_true",
                             help="Compare source-grounded verification with and without pre-write syntax validation.")
    comparisons.add_argument("--verification-contract-ab", type=Path, metavar="CONTRACTS",
                             help="Compare syntax validation with and without issue-derived tests on clean checkpoints.")
    args = parser.parse_args()
    clean_checkpoint = args.verification_edit_ab or args.verification_contract_ab is not None
    comparison_arms = (("syntax_guard", "behavior_contract") if args.verification_contract_ab else
                       ("grounded", "syntax_guard") if args.verification_edit_ab else
                       ("verification", "grounded") if args.verification_grounding_ab else
                       ("baseline", "verification") if args.verification_ab else ())
    if comparison_arms and args.adapter_manifest:
        parser.error("Verification comparisons use the pinned champion in both arms")
    shas = dict.fromkeys(comparison_arms, CHAMPION_SHA) if comparison_arms else adapter_shas(args.adapter_manifest)
    fixture = json.loads((args.inputs / "rollouts.json").read_bytes())
    template = Environment().from_string((args.inputs / "chat_template.jinja").read_text(encoding="utf-8"))
    assets = json.loads((ROOT / "assets.json").read_bytes())
    wheel, = Path(assets["wheels"]).glob("adk_eval_core-*.whl")
    match = load_matcher(wheel)
    for arm, sha in shas.items():
        verify_adapter(args.adapters / ("champion" if comparison_arms else arm), sha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output.with_suffix(".partial.json")
    report = {"adapter_sha256": shas, "source_fixture_sha256": fixture["source_fixture_sha256"],
              "driver_sha256": digest(Path(__file__).read_bytes()),
              "seeded_failures": {}, "results": {}}
    if "preservation_issues" in fixture:
        preserved = fixture["preservation_issues"]
        case_issues = {case["issue"] for case in fixture["cases"]}
        if (not isinstance(preserved, list) or not preserved or not all(isinstance(issue, str) for issue in preserved)
                or len(set(preserved)) != len(preserved) or not set(preserved) <= case_issues):
            raise ValueError("Expected distinct preservation issues within the native cases")
        report["preservation_issues"] = preserved
    graders = {}
    for case in fixture["cases"]:
        if "submission_grader" in case:
            issue = case["issue"]
            patch = (args.inputs / "snapshots" / f"{issue}.grader.patch").read_bytes()
            if digest(patch) != case["submission_grader"]["patch_sha256"]:
                raise ValueError(f"Unexpected grader patch for {issue}")
            graders[issue] = patch
    if graders:
        report["pre_submit_issues"] = sorted(graders)
    if comparison_arms:
        from submission_verification import verify_protocol

        if {case["issue"] for case in fixture["cases"]} != set(graders) | set(fixture.get("preservation_issues", [])):
            raise ValueError("Every verification comparison case must have an independent grade")
        report["verification_protocol"] = verify_protocol()
        fixture["controls"] = []
    behavioral_contracts = {}
    if args.verification_contract_ab:
        contract_specs = json.loads(args.verification_contract_ab.read_bytes())
        if (not isinstance(contract_specs, dict) or set(contract_specs) != set(graders)
                or not all(isinstance(source, str) and 0 < len(source) <= OUTPUT_LIMIT
                           for source in contract_specs.values())):
            parser.error("Issue-derived test sources must cover the development repair cases exactly")
        behavioral_contracts = contract_specs
        report["behavioral_contract_sha256"] = {
            issue: digest(source.encode("utf-8")) for issue, source in behavioral_contracts.items()
        }
    if clean_checkpoint:
        report["checkpoint_checks"] = {}
    with tempfile.TemporaryDirectory(prefix="v45-rollout-") as directory:
        root = Path(directory)
        trees = {}
        for case in fixture["cases"]:
            stage = root / case["issue"]
            stage.mkdir()
            before_edit = clean_checkpoint and case["issue"] in graders
            tree = seed_snapshot(args.inputs, case, stage, before_edit=before_edit)
            answer = fixed_check(tree, case["command"], args.deps, stage)
            if before_edit:
                if answer.get("exit_code") != 0 or " passed" not in answer.get("stdout", ""):
                    raise ValueError(f"{case['issue']} did not pass the existing tests at the clean checkpoint")
                case["initial_source_sha256"] = {
                    path: digest((tree / path).read_bytes()) for path in case["initial_source_sha256"]
                }
                report["checkpoint_checks"][case["issue"]] = answer
            elif not matches_seed_failure(case, answer):
                raise ValueError(f"{case['issue']} did not reproduce the staged source defect: {answer!r}")
            else:
                report["seeded_failures"][case["issue"]] = answer
            trees[case["issue"]] = tree
        engine, params = make_engine()
        tokenizer = engine.get_tokenizer()
        if clean_checkpoint:
            for case in fixture["cases"]:
                if case["issue"] in graders:
                    case["tokens"] = pre_edit_tokens(case["tokens"], tokenizer)
        shared_adapter = LoRARequest("champion", 1, str(args.adapters / "champion")) if comparison_arms else None
        for slot, arm in enumerate(shas, 1):
            branch = root / arm
            branch.mkdir()
            print(f"Generating {arm}", flush=True)
            request = shared_adapter or LoRARequest(arm, slot, str(args.adapters / arm))
            report["results"][arm] = run_arm(engine, params, tokenizer, request, template, fixture, trees,
                                               branch, args.deps, match, report["seeded_failures"], graders,
                                               verify_before_submit=bool(comparison_arms) and arm != "baseline",
                                               include_seeded=bool(comparison_arms) and not clean_checkpoint,
                                               grounded_feedback=arm in {"grounded", "syntax_guard", "behavior_contract"},
                                               validate_python_edits=arm in {"syntax_guard", "behavior_contract"},
                                               behavioral_contracts=behavioral_contracts if arm == "behavior_contract" else None)
            checkpoint.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.write_bytes(checkpoint.read_bytes())


if __name__ == "__main__":
    main()
