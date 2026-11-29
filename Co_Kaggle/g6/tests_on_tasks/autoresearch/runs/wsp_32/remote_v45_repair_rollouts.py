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


def seed_snapshot(bundle, row, directory):
    issue = row["issue"]
    archive = bundle / "snapshots" / f"{issue}.zip"
    with zipfile.ZipFile(archive) as z:
        z.extractall(directory)
    repo, = directory.iterdir()
    if not repo.name.endswith(row["base_commit"]):
        raise ValueError("The source snapshot does not match the pinned commit")
    for kind in ("tests", "observed"):
        patch = (bundle / "snapshots" / f"{issue}.{kind}.patch").read_bytes()
        if not patch.endswith(b"\n"):
            patch += b"\n"
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"], input=patch, check=True, cwd=repo)
    for path, sha in (row["initial_source_sha256"] | row["test_sha256"]).items():
        if digest((repo / path).read_bytes()) != sha:
            raise ValueError(f"The seeded {issue} snapshot differs from the CPU fixture at {path}")
    return repo


def failure(name, msg):
    return {"status": "error", "error_type": name, "error_message": msg}


def fixed_check(repo, command, deps, home):
    args = shlex.split(command)
    if args[:3] != ["python", "-m", "pytest"]:
        raise ValueError("Expected the fixed pytest command")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home), "PYTHONNOUSERSITE": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
           "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONPATH": os.pathsep.join(map(str, (repo / "src", repo, deps)))}
    try:
        proc = subprocess.run([sys.executable, *args[1:]], cwd=repo, env=env, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=50)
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
        if flag in ("-q", "-x", "-v", "-vv"):
            args = rest
        elif (flag, *rest[:1]) in (("-o", "addopts="), ("-p", "pytest_httpbin.plugin")):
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
    def __init__(self, row, repo, home, deps, tokens, prefix_calls, match):
        self.row, self.repo, self.home, self.deps = row, repo, home, deps
        self.tokens, self.prefix_calls, self.match = tokens, prefix_calls, match
        self.started = time.monotonic()
        self.finished = None
        self.events = []
        self.edits = 0
        self.passing_check = False
        self.end = None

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
            self.end = "verified_repair" if self.edits and self.passing_check else "unverified_submit"
            return {"status": "ok"}
        if action == "get_status":
            return {"status": "ok", "changed_files": [
                p for p, sha in self.row["initial_source_sha256"].items() if digest((self.repo / p).read_bytes()) != sha
            ]}
        if action == "run_command":
            command = args.get("command")
            fixed = self.row["command"]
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
                return failure("FileEditError", outcome.error_message or "No source changed.")
            updated, occurrences, strategy = outcome.new_content, outcome.occurrences, outcome.strategy
        self.edits += 1
        self.passing_check = False
        path.write_bytes(updated.encode("utf-8"))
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


def run_arm(engine, params, tokenizer, adapter, template, fixtures, trees, root, deps, match, seed):
    ongoing = []
    for case in fixtures["cases"]:
        home = root / case["issue"]
        home.mkdir()
        target = home / "workspace"
        shutil.copytree(trees[case["issue"]], target)
        initial = seed[case["issue"]]
        initial_turn = render_tool_extension(template, "run_command", {"command": case["command"]}, initial)
        ids = case["tokens"] + tokenizer.encode(initial_turn, add_special_tokens=False)
        ongoing.append(Episode(case, target, home, deps, ids,
                               ids.count(tokenizer.convert_tokens_to_ids(TOOL_START)), match))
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
    controls = []
    for row, (_, text, action, args, stopped) in zip(
        fixtures["controls"], generate(engine, params, tokenizer, adapter, [r["tokens"] for r in fixtures["controls"]]),
        strict=True,
    ):
        controls.append(dict(issue=row["issue"], role=row["role"], action=action, arguments=args,
                             finish_reason=stopped, text=text))
    return {"episodes": [run.result() for run in ongoing], "controls": controls}


def adapter_shas(manifest):
    if manifest is None:
        return SHAS
    values = json.loads(manifest.read_bytes())
    if (not isinstance(values, dict) or values.keys() != SHAS.keys() or values["champion"] != CHAMPION_SHA
            or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in values.values())
            or len(set(values.values())) != len(SHAS)):
        raise ValueError("Expected distinct pinned champion, candidate and random adapter digests")
    return {arm: values[arm] for arm in SHAS}


def main():
    from jinja2 import Environment
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("inputs", "adapters", "deps", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--adapter-manifest", type=Path)
    args = parser.parse_args()
    shas = adapter_shas(args.adapter_manifest)
    fixture = json.loads((args.inputs / "rollouts.json").read_bytes())
    template = Environment().from_string((args.inputs / "chat_template.jinja").read_text(encoding="utf-8"))
    assets = json.loads((ROOT / "assets.json").read_bytes())
    wheel, = Path(assets["wheels"]).glob("adk_eval_core-*.whl")
    match = load_matcher(wheel)
    for arm, sha in shas.items():
        verify_adapter(args.adapters / arm, sha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output.with_suffix(".partial.json")
    report = {"adapter_sha256": shas, "source_fixture_sha256": fixture["source_fixture_sha256"],
              "driver_sha256": digest(Path(__file__).read_bytes()),
              "seeded_failures": {}, "results": {}}
    with tempfile.TemporaryDirectory(prefix="v45-rollout-") as directory:
        root = Path(directory)
        trees = {}
        for case in fixture["cases"]:
            stage = root / case["issue"]
            stage.mkdir()
            tree = seed_snapshot(args.inputs, case, stage)
            answer = fixed_check(tree, case["command"], args.deps, stage)
            diagnostic = answer.get("details", {})
            visible = diagnostic.get("stdout", "") + diagnostic.get("stderr", "")
            if diagnostic.get("exit_code") not in (1, 2, 4) or not ("AssertionError" in visible or "SyntaxError" in visible):
                raise ValueError(f"{case['issue']} did not reproduce the staged source defect: {answer!r}")
            trees[case["issue"]] = tree
            report["seeded_failures"][case["issue"]] = answer
        engine, params = make_engine()
        tokenizer = engine.get_tokenizer()
        for slot, arm in enumerate(shas, 1):
            branch = root / arm
            branch.mkdir()
            print(f"Generating {arm}", flush=True)
            request = LoRARequest(arm, slot, str(args.adapters / arm))
            report["results"][arm] = run_arm(engine, params, tokenizer, request, template, fixture, trees,
                                               branch, args.deps, match, report["seeded_failures"])
            checkpoint.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.write_bytes(checkpoint.read_bytes())


if __name__ == "__main__":
    main()
