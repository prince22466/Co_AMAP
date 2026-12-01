"""Verify that a changed module still passes its existing tests."""

import json
import re
import shlex
from functools import wraps
from hashlib import sha256
from itertools import product
from pathlib import PurePosixPath
from weakref import WeakKeyDictionary

from generated_contract_verification import DIFF_COMMAND, PYTEST_INVOCATION


AUTHOR_TEST_INVOCATION = re.compile(r"(?:python(?:3(?:\.\d+)?)? -m )?pytest (?:-q )?(tests/test_[\w.-]+\.py)(?: -q)?")
FULL_TEST_INVOCATION = re.compile(r"(?:python(?:3(?:\.\d+)?)? -m )?pytest(?: -q)?")


RUNNER = r"""
import json, os, re, subprocess, sys, tarfile, tempfile
from pathlib import Path

names, diff = json.loads(sys.argv[1])
marker = "PRESERVATION_RESULT "

def report(status, detail="", *, test_file=None, source_context=None):
    result = {"status": status, "diagnostic": detail[:380], "test_file": test_file}
    if source_context:
        result["source_context"] = source_context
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
    if len(content) <= 640:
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
            preview = value if len(value) <= 42 else value[:41] + "…"
            changes.append(f"{sign} {preview}")
            if len(changes) == 4:
                break
    return "\n".join(["pytest diff (- expected, + actual)", *changes]) if changes else ""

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
    target = next((name for name in names if (original_root / name).is_file()), None)
    if target is None:
        report("no_existing_test")
        raise SystemExit
    def run_pytest(checkout):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(checkout / "src"), str(checkout))),
                   PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        command = [sys.executable, "-m", "pytest", "-q", "--tb=short", "-x", "-o", "addopts=",
                   "-o", "verbosity_assertions=2", target]
        return subprocess.run(command, cwd=checkout, env=env, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=7)

    original = run_pytest(original_root)
    if original.returncode or not re.search(r"\b[1-9]\d* passed\b", original.stdout):
        report("original_unqualified")
        raise SystemExit
    fixed_test_inputs = ("tests/*", "*/tests/*", "conftest.py", "*/conftest.py", "pytest.ini", ".pytest.ini",
                         "pyproject.toml", "tox.ini", "setup.cfg")
    apply = ["git", "apply", *("--exclude=" + path for path in fixed_test_inputs)]
    if subprocess.run(apply, cwd=candidate_root, input=diff.encode(), capture_output=True, timeout=4).returncode:
        report("inconclusive")
        raise SystemExit
    candidate = run_pytest(candidate_root)
    if candidate.returncode == 0 and re.search(r"\b[1-9]\d* passed\b", candidate.stdout):
        report("passed", target, test_file=target)
    elif candidate.returncode in (1, 2):
        lines = [line.strip() for line in candidate.stdout.splitlines()]
        failures = [line for line in lines if line.startswith(("FAILED ", "ERROR "))]
        frames = [line.replace("\\", "/") for line in lines if re.match(r"^\S+\.py:\d+:", line)]
        locations = [line for line in frames if line.startswith(target + ":")]
        changed = set(re.findall(r"^\+\+\+ b/([\w./-]+\.py)$", diff, re.MULTILINE))
        edited_frames = [line for line in frames if line.partition(":")[0] in changed]
        causes = [line for line in lines if re.match(r"^E\s+(assert |\w*(Error|Exception):)", line)]
        if failures:
            name, _, fallback = failures[-1].partition(" - ")
            identity = name.split("[", 1)[0].replace("\\", "/")[:104]
            detail = [identity] + [line[:66] for line in locations[:1] + edited_frames[-1:]]
            comparison = comparison_excerpt(lines)
            cause = causes[-1] if causes else fallback
            if comparison:
                detail.append(comparison)
            elif cause:
                detail.append(cause[:139])
            source_context = edited_source_context(candidate_root, edited_frames[-1]) if edited_frames else None
            report("failed", "\n".join(detail), test_file=target, source_context=source_context)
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
        path = f"tests/test_{module.stem}.py"
        if path not in paths:
            paths.append(path)
    return paths[:3]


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

    def verify(ctx, *, authored_test=None):
        remaining = ctx.remaining_time_seconds
        if remaining is not None and remaining < 35:
            return None
        raw = ctx.docker.exec(ctx.container_id, DIFF_COMMAND, timeout=5)
        if raw.exit_code or not raw.stdout:
            return None
        diff = strip_protected(raw.stdout, extra_protected_paths=list(ctx.task.test_files or ()))
        targets = existing_test_paths(diff)
        if not targets or len(diff) > 24_000:
            return None
        if authored_test is not None:
            marker = f"+++ b/{authored_test}"
            if authored_test not in targets or marker not in raw.stdout.splitlines() or marker in diff.splitlines():
                return None
            targets = [authored_test]
        previous = evidence.get(ctx)
        key = (diff, targets)
        if previous is None or previous[0] != key:
            remaining = ctx.remaining_time_seconds
            if remaining is not None and remaining < 29:
                return None
            arguments = json.dumps([targets, diff])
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
        verdict = {key: value for key, value in result.items() if key != "source_context"}
        return diff, verdict, excerpt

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
        observation = verify(ctx)
        if observation is None:
            return json.dumps(restore_checkpoint(ctx, json.loads(submit_patch(ctx))))
        diff, result, excerpt = observation
        if result["status"] == "source_changed":
            return json.dumps({"status": "error", "error_type": "SourceChangedDuringIssueCheck",
                               "error_message": "Source changed during verification. Submit again to rerun the check."})
        before = ctx.submitted_patch, ctx.patch_submitted
        reply = json.loads(submit_patch(ctx))
        if result["status"] == "failed" and reply.get("error_type") == "IssueCheckFailed":
            warned[ctx] = diff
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
                if warned.get(ctx) != diff:
                    ctx.submitted_patch, ctx.patch_submitted = before
                    warned[ctx] = diff
                    preserving = preservation_checkpoints.get(ctx)
                    guidance = "An existing test fails with this patch. Repair the regression. "
                    retry = "If the public issue requires this behavior change, submit the same patch again."
                    if public_check_passed:
                        guidance = ("This exact patch passed the public issue check, and an original test failed. "
                                    "Compare the original assertion with the issue. ")
                    if preserving and preservation_checkpoint_can_replace(
                        preserving[1], result | {"disposition": "accepted_on_retry"}, public_check
                    ):
                        retry = "Submit the same patch again to use the earlier patch that passed the original tests."
                    reply = {"status": "error", "error_type": "ExistingTestRegression",
                             "error_message": guidance + retry,
                             "preservation_verification": result | {"disposition": "warned"}}
                    if excerpt:
                        reply["details"] = {"source_context": excerpt}
                    return json.dumps(reply)
                result = result | {"disposition": "accepted_on_retry"}
        reply["preservation_verification"] = result
        return json.dumps(restore_checkpoint(ctx, reply))

    @wraps(run_command)
    def command(ctx, command):
        reply = run_command(ctx, command)
        looks_like_check = command.strip() == "git diff --check" or "pytest" in command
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
        if (FULL_TEST_INVOCATION.fullmatch(command.strip()) and result.get("status") == "error"
                and details.get("exit_code") in (1, 2)):
            observation = verify(ctx)
            if observation is not None:
                _, verification, excerpt = observation
                if verification["status"] == "failed":
                    result["error_message"] = "Pytest failed. The relevant original test also fails with this source patch."
                    result["details"] = {key: value for key, value in details.items() if key not in {"stdout", "stderr"}}
                    if excerpt:
                        result["details"]["source_context"] = excerpt
                    result["preservation_verification"] = verification
                    return json.dumps(result)
                if verification["status"] == "passed":
                    result["error_message"] = "Full pytest failed. The relevant original test passed on this source patch."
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
        if command.strip() != "git diff --check" and public_check.get("status") != "checked":
            return reply
        observation = verify(ctx)
        if observation is None:
            return reply
        diff, verification, _ = observation
        result["preservation_verification"] = verification
        if checkpoint_verified(public_check, verification, diff):
            checkpoints[ctx] = (diff, public_check, verification)
            result["message"] = "Saved this exact patch after it passed the public issue check and the original tests."
        if verification["status"] == "failed":
            result["message"] = "The patch breaks an existing test. Fix the regression and rerun the check."
        return json.dumps(result)

    return submit, command
