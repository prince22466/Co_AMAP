"""Verify that a changed module still passes its existing tests."""

import json
import re
import shlex
from functools import wraps
from hashlib import sha256
from itertools import product
from pathlib import PurePosixPath
from weakref import WeakKeyDictionary

from generated_contract_verification import DIFF_CHECK_COMMANDS, DIFF_COMMAND, ORIGINAL_TEST_FOR_PROBE, PYTEST_INVOCATION


AUTHOR_TEST_INVOCATION = re.compile(r"(?:python(?:3(?:\.\d+)?)? -m )?pytest (?:-q )?(tests/(?:[\w.-]+/)*test_[\w.-]+\.py)(?: -q)?")
FULL_TEST_INVOCATION = re.compile(r"(?:python(?:3(?:\.\d+)?)? -m )?pytest(?: -q)?(?: tests/?)?")


RUNNER = r"""
import ast, json, os, re, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

names, diff, issue, *preferences = json.loads(sys.argv[1])
marker = "PRESERVATION_RESULT "

def report(status, detail="", *, test_file=None, source_context=None, test_context=None, failed_test_functions=0,
           skipped_original_tests=()):
    result = {"status": status, "diagnostic": detail[:700], "test_file": test_file}
    if failed_test_functions:
        result["failed_test_functions"] = failed_test_functions
    if source_context:
        result["source_context"] = source_context
    if test_context:
        result["test_context"] = test_context
    if skipped_original_tests:
        result["skipped_original_tests"] = skipped_original_tests
    print(marker + json.dumps(result))

def edited_source_context(checkout, frame):
    filename, line_number, _ = frame.split(":", 2)
    path = (checkout / filename).resolve()
    if not path.is_relative_to(checkout):
        return None
    try:
        if path.stat().st_size > 250_000:
            return None
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return None
    line = int(line_number)
    if not 1 <= line <= len(lines):
        return None
    start, stop = max(1, line - 3), min(len(lines), line + 3)
    content = "\n".join(lines[start - 1:stop])
    if len(content) <= 720:
        return {"filepath": filename, "start_line": start, "end_line": stop, "exception_line": line,
                "content": content}

def comparison_excerpt(lines):
    header = next((index for index, line in enumerate(lines) if re.fullmatch(r"E\s+Full diff:", line)), None)
    if header is None:
        return ""
    changes = []
    for line in lines[header + 1:]:
        if not line.startswith(("E ", "E\t")):
            break
        match = re.match(r"E\s+([+-])\s+(\S.*)", line)
        if match:
            sign, value = match.groups()
            value = re.sub(r"(.)\1{11,}", lambda run: f"{run[1]}×{len(run[0])}", value)
            preview = value if len(value) <= 48 else value[:47] + "…"
            changes.append(f"{sign} {preview}")
            if len(changes) == 4:
                break
    return "\n".join(["pytest diff (- expected, + actual)", *changes]) if changes else ""

def failure_section(lines, node_id):
    base, bracket, parameter = node_id.partition("[")
    case = base.rsplit("::", 1)[-1] + bracket + parameter
    header = re.compile(r"_{3,}\s+(.+?)\s+_{3,}")
    selected = []
    found = False
    for line in lines:
        stripped = line.strip()
        match = header.fullmatch(stripped)
        if found and (match or stripped.startswith("====")):
            break
        if found:
            selected.append(line)
        elif match and (match[1] == case or match[1].endswith("." + case)):
            found = True
    return selected

def original_case_inputs(checkout, target, frame, lines):
    if not frame or not lines:
        return ""
    try:
        path = (checkout / target).resolve()
        if not path.is_relative_to(checkout) or path.stat().st_size > 250_000:
            return ""
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return ""
    _, line, location = frame.split(":", 2)
    failure_line = int(line)
    test = next((node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and location == " in " + node.name and node.lineno <= failure_line <= node.end_lineno), None)
    if test is None:
        return ""
    names = []
    for decorator in test.decorator_list:
        if not isinstance(decorator, ast.Call) or getattr(decorator.func, "attr", None) != "parametrize":
            continue
        argnames = decorator.args[0] if decorator.args else next(
            (kw.value for kw in decorator.keywords if kw.arg == "argnames"), None
        )
        try:
            declared = ast.literal_eval(argnames)
        except (ValueError, SyntaxError):
            continue
        if isinstance(declared, str):
            declared = [name.strip() for name in declared.split(",")]
        if isinstance(declared, (tuple, list)):
            names.extend(name for name in declared if isinstance(name, str) and name.isidentifier())
    values = {}
    inside_test = False
    for line in lines:
        if line.strip().replace("\\", "/") == frame:
            inside_test = True
            continue
        if inside_test and re.match(r"^\S+\.py:\d+:", line):
            break
        match = re.fullmatch(r"\s{8,}([A-Za-z_]\w*)\s+= (.{1,140})", line)
        if match and inside_test and match[1] in names:
            try:
                value = ast.literal_eval(match[2])
            except (ValueError, SyntaxError):
                continue
            if type(value) in {str, int, float, bool, bytes, type(None)}:
                values[match[1]] = repr(value)
    entries = [f"{name}={values[name]}" for name in dict.fromkeys(names) if name in values]
    details = ["Test parameter values: " + ", ".join(entries)] if entries else []
    fixture_env = {}
    for statement in test.body:
        if statement.end_lineno >= failure_line:
            break
        call = statement.value if isinstance(statement, ast.Expr) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "setenv"
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "monkeypatch"
                and len(call.args) == 2 and not call.keywords
                and all(isinstance(arg, ast.Constant) and isinstance(arg.value, str) for arg in call.args)):
            key, value = (arg.value for arg in call.args)
            if re.fullmatch(r"[A-Za-z_]\w{0,59}", key) and len(value) <= 120:
                fixture_env[key] = value
    if fixture_env:
        details.append("Environment declared in the original test: " + ", ".join(
            f"{key}={value!r}" for key, value in list(fixture_env.items())[:2]))
    return "\n".join(details)[:470]

def behavior_words(text):
    camel_split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    generic = {"fix", "support", "use", "add", "new", "test", "tests", "using", "when", "with", "from",
               "will", "should", "that", "into", "code", "model", "utils", "function", "method",
               "case", "values", "type", "return", "none", "this", "true", "false", "self"}
    return {word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us")) else word
            for word in re.findall(r"[a-z0-9]{3,}", camel_split.lower()) if word not in generic}


def changed_sources(checkout, diff_text):
    changed = {}
    source = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            source = None
        elif match := re.fullmatch(r"--- a/([\w./-]+\.py)", line):
            source = match[1]
        elif source and (hunk := re.match(r"^@@ -(\d+)(?:,(\d+))? \+", line)):
            start = int(hunk[1])
            changed.setdefault(source, []).append((start, start + int(hunk[2] or 1) - 1))
    for source, ranges in changed.items():
        relative = Path(source)
        path = (checkout / relative).resolve()
        if any(part in {"test", "tests"} for part in relative.parts) or not path.is_relative_to(checkout):
            continue
        parts = relative.with_suffix("").parts
        module = ".".join(parts[1:] if parts[0] == "src" else parts)
        try:
            if path.stat().st_size > 250_000:
                continue
            definitions = [node for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                           if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        except (OSError, UnicodeError, SyntaxError):
            continue
        names = set()
        for start, end in ranges:
            covered = [node for node in definitions if node.lineno <= end and node.end_lineno >= start
                       and not node.name.startswith("__")]
            if covered:
                inner = min(covered, key=lambda node: node.end_lineno - node.lineno)
                names.add(inner.name)
        yield module, names


def select_original_tests(checkout, diff_text, public_issue, direct_names):
    tests_dir = checkout / "tests"
    if not tests_dir.is_dir():
        return []
    title = next((line for line in public_issue.splitlines() if line.strip()), "")
    title_words = behavior_words(title)
    body_words = behavior_words(re.sub(r"https?://\S+", "", public_issue[:1800]))
    sources = list(changed_sources(checkout, diff_text))
    symbols = {name for _, names in sources for name in names}
    symbol_words = set().union(*(behavior_words(name) for name in symbols))
    candidates = set(direct_names)
    ranked = []
    for path in sorted(tests_dir.rglob("test_*.py"))[:1200]:
        name = path.relative_to(checkout).as_posix()
        try:
            if path.stat().st_size > 150_000 or not path.resolve().is_relative_to(checkout):
                continue
            body = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        file_words = behavior_words(path.stem)
        test_names = re.findall(r"^\s*(?:async\s+)?def\s+(test_\w+)", body, flags=re.MULTILINE)
        matched_names = max((len(title_words & behavior_words(n)) for n in test_names), default=0)
        title_matches = max(len(title_words & file_words), matched_names)
        exact_symbols = sum(bool(re.search(rf"\b{re.escape(symbol)}\b", body)) for symbol in symbols)
        imported_module = any("." in module and re.search(rf"\b{re.escape(module)}\b", body)
                              for module, _ in sources)
        if name not in candidates and not (title_matches >= 2 or exact_symbols or imported_module):
            continue
        score = (7 * min(title_matches, 3) + 10 * min(exact_symbols, 2) + 5 * imported_module
                 + 3 * min(len(file_words & symbol_words), 3) + min(len(file_words & body_words), 4)
                 + 4 * (name in candidates))
        ranked.append((-score, name))
    return [name for _, name in sorted(ranked)[:2]]

result = subprocess.run(["git", "rev-parse", "--verify", "_swegemma_baseline"],
                        capture_output=True, text=True)
ref = result.stdout.strip() if result.returncode == 0 else "HEAD"
with tempfile.TemporaryDirectory(prefix="wsp-preservation-") as directory:
    root = Path(directory)
    if subprocess.run(["git", "archive", "-o", str(root / "source.tar"), ref], timeout=4).returncode:
        report("inconclusive")
        raise SystemExit
    original_root, candidate_root = root / "original", root / "candidate"
    with tarfile.open(root / "source.tar") as archive:
        archive.extractall(original_root, filter="data")
        archive.extractall(candidate_root, filter="data")
    targets = (select_original_tests(original_root, diff, issue, names) if issue is not None else
               [name for name in names if (original_root / name).resolve().is_relative_to(original_root)
                and (original_root / name).is_file()])
    if preferences and preferences[0]:
        preferred = preferences[0]
        path = (original_root / preferred).resolve()
        if path.is_relative_to(original_root) and path.is_file():
            targets = list(dict.fromkeys([preferred, *targets]))[:2]
    if not targets:
        report("no_existing_test")
        raise SystemExit
    deadline = time.monotonic() + 17

    def run_pytest(checkout, target, timeout):
        paths = (str(checkout / "src"), str(checkout), os.environ.get("G6_TEST_FIXTURE_ROOT"))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)),
                   PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        command = [sys.executable, "-m", "pytest", "-q", "--tb=short", "--showlocals", "--maxfail=4", "-o", "addopts=",
                   "-o", "verbosity_assertions=2"]
        command.append(target)
        try:
            return subprocess.run(command, cwd=checkout, env=env, capture_output=True, encoding="utf-8",
                                  errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    original_detail = []
    qualified = False
    for target in targets:
        timeout = min(5, deadline - time.monotonic() - 7)
        if timeout <= 0:
            break
        original = run_pytest(original_root, target, timeout)
        if original and original.returncode == 0 and re.search(r"\b[1-9]\d* passed\b", original.stdout):
            qualified = True
            break
        reason = "timed out" if original is None else f"exit {original.returncode}"
        if original:
            lines = (original.stdout + "\n" + original.stderr).splitlines()
            error = next((line.strip() for line in lines if re.search(r"ModuleNotFoundError:|ImportError:", line)), "")
            if error:
                reason += ", " + error[:115]
        original_detail.append(f"{target}: {reason}")
    if not qualified:
        report("original_unqualified", "\n".join(original_detail), test_file=targets[0])
        raise SystemExit
    fixed_test_inputs = ("tests/*", "*/tests/*", "conftest.py", "*/conftest.py", "pytest.ini", ".pytest.ini",
                         "pyproject.toml", "tox.ini", "setup.cfg")
    apply = ["git", "apply", *("--exclude=" + path for path in fixed_test_inputs)]
    if subprocess.run(apply, cwd=candidate_root, input=diff.encode(), capture_output=True, timeout=4).returncode:
        report("inconclusive")
        raise SystemExit
    candidate = run_pytest(candidate_root, target, max(0.1, deadline - time.monotonic()))
    if candidate is None:
        report("inconclusive", "The selected tests timed out on the candidate.", test_file=target)
        raise SystemExit
    if candidate.returncode == 0 and re.search(r"\b[1-9]\d* passed\b", candidate.stdout):
        report("passed", target, test_file=target, skipped_original_tests=original_detail)
    elif candidate.returncode in (1, 2):
        raw_lines = candidate.stdout.splitlines()
        lines = [line.strip() for line in raw_lines]
        failures = [line for line in lines if line.startswith(("FAILED ", "ERROR "))]
        if failures:
            distinct_fns = len({f.split(" - ", 1)[0].split("[", 1)[0] for f in failures})
            name, _, fallback = failures[0].partition(" - ")
            identity = name.replace("\\", "/")[:150]
            section = failure_section(raw_lines, name.partition(" ")[2])
            if section:
                lines = [line.strip() for line in section]
            frames = [line.replace("\\", "/") for line in lines if re.match(r"^\S+\.py:\d+:", line)]
            locations = [line for line in frames if line.startswith(target + ":")]
            changed = set(re.findall(r"^\+\+\+ b/([\w./-]+\.py)$", diff, re.MULTILINE))
            edited_frames = [line for line in frames if line.partition(":")[0] in changed]
            causes = [line for line in lines if re.match(r"^E\s+", line) and not re.match(r"^E\s+Full diff:", line)]
            detail = [identity] + [line[:80] for line in locations[:1] + edited_frames[-1:]]
            if locations and (inputs := original_case_inputs(original_root, target, locations[0], section)):
                detail.append(inputs)
            comparison = comparison_excerpt(lines)
            if comparison:
                detail.append(comparison)
            elif causes:
                detail.extend(line[:150] for line in causes[:3])
            elif fallback:
                detail.append(fallback[:150])
            source_context = edited_source_context(candidate_root, edited_frames[-1]) if edited_frames else None
            test_context = edited_source_context(candidate_root, locations[0]) if locations else None
            report("failed", "\n".join(detail), test_file=target, source_context=source_context,
                   test_context=test_context, failed_test_functions=distinct_fns, skipped_original_tests=original_detail)
        else:
            report("inconclusive")
    else:
        report("inconclusive")
"""


def existing_test_paths(diff):
    """Derive a bounded list of likely existing tests from changed module names."""
    paths = []
    for raw in re.findall(r"^\+\+\+ b/([\w./-]+\.py)$", diff, re.MULTILINE):
        module = PurePosixPath(raw)
        if any(part in {"test", "tests"} for part in module.parts) or module.stem.startswith("test_"):
            continue
        candidates = [f"tests/test_{module.stem}.py"]
        stripped = module.stem.lstrip("_")
        if stripped and stripped != module.stem:
            candidates.append(f"tests/test_{stripped}.py")
        for path in candidates:
            if path not in paths:
                paths.append(path)
    return paths[:4]


def checkpoint_verified(public_check, old_tests, diff):
    return (public_check.get("status") == "checked" and old_tests.get("status") == "passed"
            and public_check.get("patch_sha256") == sha256(diff.encode()).hexdigest())


def checkpoint_restoration_allowed(reply, current, checkpoint):
    if checkpoint is None or not current or current == checkpoint or reply.get("status") != "ok":
        return False
    return any(reply.get(key, {}).get("disposition") == "accepted_on_retry"
               for key in ("generated_verification", "preservation_verification"))


def verify_checkpoint_protocol():
    count = 0
    source = "checkpoint patch"
    digest = sha256(source.encode()).hexdigest()
    for public, legacy, same in product(("checked", "failed", "unqualified"),
                                        ("passed", "failed", "inconclusive"), (False, True)):
        stamp = {"status": public, "patch_sha256": digest if same else "different patch"}
        expected = (public, legacy, same) == ("checked", "passed", True)
        if checkpoint_verified(stamp, {"status": legacy}, source) != expected:
            raise ValueError(f"Invalid checkpoint evidence decision for {public}/{legacy}/{same}")
        count += 1
    for saved, captured, same, ok, public_retry, legacy_retry in product((False, True), repeat=6):
        reply = {"status": "ok" if ok else "error"}
        for field, retry in (("generated_verification", public_retry), ("preservation_verification", legacy_retry)):
            if retry:
                reply[field] = {"disposition": "accepted_on_retry"}
        expected = saved and captured and not same and ok and (public_retry or legacy_retry)
        current = (source if same else "other patch") if captured else None
        if checkpoint_restoration_allowed(reply, current, source if saved else None) != expected:
            raise ValueError("Invalid checkpoint restoration decision")
        count += 1
    return {"cases_checked": count, "property": "An exact checkpoint passing both checks can replace a different patch only after a failing retry is accepted"}


def preservation_checkpoint_can_replace(earlier, current, public_check):
    test_file = earlier.get("test_file")
    return (earlier.get("status") == "passed" and bool(test_file) and current.get("test_file") == test_file
            and current.get("status") == "failed" and current.get("disposition") == "accepted_on_retry"
            and public_check.get("status") != "checked")


def verify_preservation_checkpoint_protocol():
    count = 0
    for passed, matched, known_file, failed, retried, public_pass in product((False, True), repeat=6):
        earlier = {"status": "passed" if passed else "inconclusive", "test_file": "tests/test_case.py" if known_file else None}
        current = {"status": "failed" if failed else "passed",
                   "test_file": earlier["test_file"] if matched else "tests/test_other.py",
                   "disposition": "accepted_on_retry" if retried else "warned"}
        public = {"status": "checked" if public_pass else "unqualified"}
        expected = (passed, matched, known_file, failed, retried, public_pass) == (True, True, True, True, True, False)
        if preservation_checkpoint_can_replace(earlier, current, public) != expected:
            raise ValueError("Invalid preservation checkpoint restoration decision")
        count += 1
    return {"cases_checked": count, "property": "A preserving patch can replace a confirmed regression in the same original tests unless the current patch is issue-certified"}


def preservation_hooks(submit_patch, run_command, strip_protected):
    evidence = WeakKeyDictionary()
    warned = WeakKeyDictionary()
    checkpoints = WeakKeyDictionary()
    preservation_checkpoints = WeakKeyDictionary()
    last_nonempty_patch = WeakKeyDictionary()

    def verify(ctx, *, authored_test=None, preferred=None, raw=None):
        remaining = ctx.remaining_time_seconds
        if remaining is not None and remaining < 35:
            return None
        if raw is None:
            raw = ctx.docker.exec(ctx.container_id, DIFF_COMMAND, timeout=5)
        if raw.exit_code or not raw.stdout:
            return None
        diff = strip_protected(raw.stdout, extra_protected_paths=list(ctx.task.test_files or ()))
        targets = existing_test_paths(diff)
        if (not targets and not preferred) or len(diff) > 24_000:
            return None
        if authored_test is not None:
            marker = f"+++ b/{authored_test}"
            if marker not in raw.stdout.splitlines() or marker in diff.splitlines():
                return None
            targets = [authored_test]
        previous = evidence.get(ctx)
        key = (diff, authored_test, preferred)
        cached = (previous is not None and previous[0][:2] == key[:2]
                  and (previous[0] == key or preferred is None and previous[1]["status"] in {"passed", "failed"}))
        if not cached:
            remaining = ctx.remaining_time_seconds
            if remaining is not None and remaining < 29:
                return None
            issue = None if authored_test is not None else getattr(ctx.task, "problem_statement", "")[:1800]
            inputs = [targets, diff, issue]
            if preferred:
                inputs.append(preferred)
            arguments = json.dumps(inputs)
            command = "cd /workspace && python3 -c " + shlex.quote(RUNNER) + " " + shlex.quote(arguments)
            run = ctx.docker.exec(ctx.container_id, command, timeout=23)
            marker = "PRESERVATION_RESULT "
            observations = [line[len(marker):] for line in (run.stdout or "").splitlines() if line.startswith(marker)]
            result = json.loads(observations[-1]) if not run.exit_code and len(observations) == 1 else {
                "status": "inconclusive", "diagnostic": ""}
            evidence[ctx] = (key, result)
        else:
            result = previous[1]

        if result["status"] in {"passed", "failed"}:
            current = ctx.docker.exec(ctx.container_id, DIFF_COMMAND, timeout=5)
            if current.exit_code or current.stdout != raw.stdout:
                result = {"status": "source_changed", "diagnostic": "Source changed while running the original tests."}
        excerpt = result.get("source_context")
        test_excerpt = result.get("test_context")
        verdict = {key: value for key, value in result.items() if key not in {"source_context", "test_context"}}
        return diff, verdict, (excerpt, test_excerpt)

    def restore_checkpoint(ctx, reply):
        saved = checkpoints.get(ctx)
        source = saved[0] if saved else None
        if checkpoint_restoration_allowed(reply, ctx.submitted_patch, source):
            diff, public_check, old_tests = saved
            if checkpoint_verified(public_check, old_tests, diff):
                ctx.submitted_patch = diff
                return reply | {"patch_size": len(diff), "files_changed": diff.count("diff --git"),
                                "message": "Submitted an earlier patch that passed both checks.",
                                "generated_verification": public_check | {"disposition": "restored_checkpoint"},
                                "preservation_verification": old_tests | {"disposition": "restored_checkpoint"}}
        preserving = preservation_checkpoints.get(ctx)
        source = preserving[0] if preserving else None
        if checkpoint_restoration_allowed(reply, ctx.submitted_patch, source):
            diff, old_tests = preserving
            current, public_check = reply.get("preservation_verification", {}), reply.get("generated_verification", {})
            if preservation_checkpoint_can_replace(old_tests, current, public_check):
                ctx.submitted_patch = diff
                return reply | {"patch_size": len(diff), "files_changed": diff.count("diff --git"),
                                "message": "Submitted the earlier patch that passed the original tests.",
                                "generated_verification": {"status": "uncertified_checkpoint"},
                                "preservation_verification": old_tests | {"disposition": "restored_preservation_checkpoint",
                                                                         "patch_sha256": sha256(diff.encode()).hexdigest()}}
        return reply

    @wraps(submit_patch)
    def submit(ctx):
        raw_diff = ctx.docker.exec(ctx.container_id, DIFF_COMMAND, timeout=5)
        if raw_diff.exit_code == 0:
            stripped = strip_protected(raw_diff.stdout or "", extra_protected_paths=list(ctx.task.test_files or ()))
            if not stripped.strip():
                saved_patch = last_nonempty_patch.get(ctx)
                if saved_patch:
                    ctx.submitted_patch = saved_patch
                    ctx.patch_submitted = True
                    return json.dumps({
                        "status": "ok",
                        "patch_size": len(saved_patch),
                        "files_changed": saved_patch.count("diff --git"),
                        "message": "Retained earlier non-empty submitted patch. Stop calling tools and output your final summary.",
                        "generated_verification": {"status": "retained_earlier_patch"},
                    })
                if ctx.remaining_time_seconds is None or ctx.remaining_time_seconds >= 20:
                    return json.dumps({
                        "status": "error",
                        "error_type": "EmptySourcePatch",
                        "error_message": "No changes eligible for submission. Edit the package source before submitting.",
                    })

        observation = verify(ctx, raw=raw_diff)
        if observation is None:
            raw_reply = restore_checkpoint(ctx, json.loads(submit_patch(ctx)))
            if raw_reply.get("status") == "ok" and getattr(ctx, "submitted_patch", None):
                last_nonempty_patch[ctx] = ctx.submitted_patch
                raw_reply.setdefault("next_step", "Patch recorded. Stop calling tools and return a concise final summary now.")
            return json.dumps(raw_reply)
        diff, result, (excerpt, test_excerpt) = observation
        if result["status"] == "source_changed":
            return json.dumps({"status": "error", "error_type": "SourceChangedDuringIssueCheck",
                               "error_message": "Source changed during verification. Submit again to rerun the check."})
        before = ctx.submitted_patch, ctx.patch_submitted
        scope = ORIGINAL_TEST_FOR_PROBE.set(result.get("test_file") if result["status"] in {"passed", "failed"} else None)
        try:
            reply = json.loads(submit_patch(ctx))
        finally:
            ORIGINAL_TEST_FOR_PROBE.reset(scope)
        if result["status"] == "failed" and reply.get("error_type") == "IssueCheckFailed":
            warned[ctx] = (diff, 1)
        if reply.get("status") == "ok" and result["status"] in {"passed", "failed"}:
            if ctx.submitted_patch != diff:
                ctx.submitted_patch, ctx.patch_submitted = before
                return json.dumps({"status": "error", "error_type": "SourceChangedDuringIssueCheck",
                                   "error_message": "Source changed after verification. Submit again to rerun the check."})
            if result["status"] == "failed":
                public_check = reply.get("generated_verification", {})
                public_check_passed = (public_check.get("status") == "checked"
                                       and public_check.get("patch_sha256") == sha256(diff.encode()).hexdigest())
                result = result | {"public_check_passed": public_check_passed}
                preserving = preservation_checkpoints.get(ctx)
                can_restore = bool(preserving and preservation_checkpoint_can_replace(
                    preserving[1], result | {"disposition": "accepted_on_retry"}, public_check
                ))
                max_warnings = 2 if (
                    result.get("failed_test_functions", 1) >= 2 and not public_check_passed
                    and (ctx.remaining_time_seconds is None or ctx.remaining_time_seconds >= 25)
                    and not can_restore
                ) else 1
                prev_diff, prev_count = warned.get(ctx, (None, 0))
                if prev_diff != diff or prev_count < max_warnings:
                    ctx.submitted_patch, ctx.patch_submitted = before
                    warned[ctx] = (diff, (prev_count + 1) if prev_diff == diff else 1)
                    guidance = "An existing test fails with this patch. Repair the regression. "
                    if max_warnings == 2 and warned[ctx][1] == 1:
                        guidance = "Multiple existing tests fail with this patch. Fix these regressions before retrying submission. "
                    retry = "If the public issue requires this behavior change, submit the same patch again."
                    if public_check_passed:
                        guidance = ("This exact patch passed the public issue check, and an original test failed. "
                                    "Compare the original assertion with the issue. ")
                    if can_restore:
                        retry = "Submit the same patch again to use the earlier patch that passed the original tests."
                    reply = {"status": "error", "error_type": "ExistingTestRegression",
                             "error_message": guidance + retry,
                             "preservation_verification": result | {"disposition": "warned"}}
                    details = {}
                    if excerpt:
                        details["source_context"] = excerpt
                    if test_excerpt:
                        details["test_context"] = test_excerpt
                    if details:
                        reply["details"] = details
                    return json.dumps(reply)
                result = result | {"disposition": "accepted_on_retry"}
        reply["preservation_verification"] = result
        final_reply = restore_checkpoint(ctx, reply)
        if final_reply.get("status") == "ok" and getattr(ctx, "submitted_patch", None):
            last_nonempty_patch[ctx] = ctx.submitted_patch
            final_reply.setdefault("next_step", "Patch recorded. Stop calling tools and return a concise final summary now.")
        return json.dumps(final_reply)

    @wraps(run_command)
    def command(ctx, command):
        reply = run_command(ctx, command)
        diff_check = command.strip() in DIFF_CHECK_COMMANDS
        looks_like_check = diff_check or "pytest" in command
        if not looks_like_check:
            return reply
        result = json.loads(reply)
        authored = AUTHOR_TEST_INVOCATION.fullmatch(command.strip())
        details = result.get("details") or {}
        message = result.get("error_message")
        if (result.get("error_type") == "CommandError" and PYTEST_INVOCATION.fullmatch(command.strip())
                and message and message == (details.get("stderr") or details.get("stdout"))):
            result["error_message"] = "Pytest failed. See the command output."
            reply = json.dumps(result, ensure_ascii=False)
        if (PYTEST_INVOCATION.fullmatch(command.strip()) and result.get("status") == "error"
                and details.get("exit_code") == 4
                and "file or directory not found" in (details.get("stderr") or "") + (details.get("stdout") or "")):
            match = re.search(r"\b(test_[\w.-]+\.py)\b", command)
            remaining = getattr(ctx, "remaining_time_seconds", None)
            if match and (remaining is None or remaining >= 12):
                found = ctx.docker.exec(
                    ctx.container_id,
                    "cd /workspace && find tests -maxdepth 4 -name " + shlex.quote(match.group(1)),
                    timeout=4,
                )
                paths = sorted((found.stdout or "").splitlines(), key=len)
                if found.exit_code == 0 and paths:
                    target_path = paths[0].strip()
                    rerun = ctx.docker.exec(
                        ctx.container_id,
                        f"cd /workspace && PYTHONPATH=src:. python3 -m pytest -q --tb=short --maxfail=4 {shlex.quote(target_path)}",
                        timeout=12,
                    )
                    output = ((rerun.stdout or "") + "\n" + (rerun.stderr or "")).strip()
                    result["error_message"] = f"Original pytest path not found; ran {target_path} instead (exit {rerun.exit_code})."
                    result["resolved_pytest"] = {"path": target_path, "exit_code": rerun.exit_code, "output": output[-2_000:]}
                    return json.dumps(result, ensure_ascii=False)
        missing_path = (PYTEST_INVOCATION.fullmatch(command.strip()) and details.get("exit_code") == 4
                        and "file or directory not found" in (details.get("stderr") or "") + (details.get("stdout") or ""))
        suite_failed = (FULL_TEST_INVOCATION.fullmatch(command.strip())
                        and (details.get("exit_code") in (1, 2) or result.get("error_type") == "TimeoutExceeded"))
        if result.get("status") == "error" and (missing_path or suite_failed):
            output = (details.get("stdout") or "") + "\n" + (details.get("stderr") or "")
            failure = re.search(r"(?m)^FAILED (tests/(?:[\w.-]+/)*test_[\w.-]+\.py)(?=::|\s|$)", output)
            observation = verify(ctx, preferred=failure[1] if failure else None)
            if observation is not None:
                _, verification, (excerpt, test_excerpt) = observation
                test = verification.get("test_file")
                prefix = "The requested pytest path is absent. " if missing_path else "Full pytest failed. "
                if result.get("error_type") == "TimeoutExceeded":
                    prefix = "Full pytest timed out. "
                if verification["status"] == "failed":
                    result["error_message"] = prefix + f"The original test {test} passes on the original code and fails with this patch."
                    result["details"] = {key: value for key, value in details.items() if key not in {"stdout", "stderr"}}
                    if excerpt:
                        result["details"]["source_context"] = excerpt
                    if test_excerpt:
                        result["details"]["test_context"] = test_excerpt
                    result["preservation_verification"] = verification
                    return json.dumps(result)
                if verification["status"] == "passed":
                    result["error_message"] = prefix + f"The original test {test} passes with this patch. Reproduce the reported behavior separately."
                    result["preservation_verification"] = verification
                    return json.dumps(result)
        if authored and result.get("status") == "error" and details.get("exit_code") == 1:
            observation = verify(ctx, authored_test=authored[1])
            if observation is not None:
                diff, verification, _ = observation
                result["preservation_verification"] = verification
                if verification["status"] == "passed" and verification.get("test_file") == authored[1]:
                    preservation_checkpoints[ctx] = (diff, verification)
                    result["message"] = "The original tests pass with this source patch. Check the assertion you added before revising the source."
                    result["preservation_verification"] = verification | {"disposition": "saved_preservation_checkpoint",
                                                                           "patch_sha256": sha256(diff.encode()).hexdigest()}
                return json.dumps(result)
        if result.get("status") != "ok":
            return reply
        public_check = result.get("generated_verification", {})
        if not diff_check and public_check.get("status") != "checked":
            return reply
        observation = verify(ctx)
        if observation is None:
            return reply
        diff, verification, _ = observation
        result["preservation_verification"] = verification
        if diff_check and verification["status"] == "failed":
            source, test = observation[2]
            result["message"] = "The original test failed on this patch. Use its diagnostic to repair the regression and rerun the check."
            result["verification_context"] = {key: value for key, value in (("source", source), ("test", test)) if value}
        if checkpoint_verified(public_check, verification, diff):
            checkpoints[ctx] = (diff, public_check, verification)
            result["message"] = "Saved this exact patch after it passed the public issue check and the original tests."
        if verification["status"] == "failed":
            result["message"] = "The patch breaks an existing test. Fix the regression and rerun the check."
        return json.dumps(result)

    return submit, command
