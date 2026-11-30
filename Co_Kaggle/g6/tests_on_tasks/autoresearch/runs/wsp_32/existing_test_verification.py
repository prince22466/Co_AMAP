"""Verify that a changed module still passes its existing tests."""

import json
import re
import shlex
from functools import wraps
from hashlib import sha256
from itertools import product
from pathlib import PurePosixPath
from weakref import WeakKeyDictionary

from generated_contract_verification import DIFF_COMMAND


RUNNER = r"""
import json, os, re, subprocess, sys, tarfile, tempfile
from pathlib import Path

names, diff = json.loads(sys.argv[1])
marker = "PRESERVATION_RESULT "

def report(status, detail=""):
    print(marker + json.dumps({"status": status, "diagnostic": detail[:380]}))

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
        command = [sys.executable, "-m", "pytest", "-q", "--tb=short", "-x", "-o", "addopts=", target]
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
        report("passed", target)
    elif candidate.returncode in (1, 2):
        lines = [line.strip() for line in candidate.stdout.splitlines()]
        failures = [line for line in lines if line.startswith(("FAILED ", "ERROR "))]
        locations = [line for line in lines if line.replace("\\", "/").startswith(target + ":")]
        causes = [line for line in lines if re.match(r"^E\s+(assert |\w*(Error|Exception):)", line)]
        if failures:
            report("failed", "\n".join(failures[-1:] + locations[:1] + causes[-1:]))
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


def preservation_hooks(submit_patch, run_command, strip_protected):
    evidence = WeakKeyDictionary()
    warned = WeakKeyDictionary()
    checkpoints = WeakKeyDictionary()

    def verify(ctx):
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
        previous = evidence.get(ctx)
        if previous is None or previous[0] != diff:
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
            evidence[ctx] = (diff, result)
        else:
            result = previous[1]

        if result["status"] == "failed":
            current = ctx.docker.exec(ctx.container_id, DIFF_COMMAND, timeout=5)
            if current.exit_code or current.stdout != raw.stdout:
                result = {"status": "source_changed", "diagnostic": "Source changed while running the original tests."}
        return diff, result

    def restore_checkpoint(ctx, reply):
        saved = checkpoints.get(ctx)
        source = saved[0] if saved else None
        if not checkpoint_restoration_allowed(reply, ctx.submitted_patch, source):
            return reply
        diff, public_check, old_tests = saved
        if not checkpoint_verified(public_check, old_tests, diff):
            return reply
        ctx.submitted_patch = diff
        return reply | {"patch_size": len(diff), "files_changed": diff.count("diff --git"),
                        "message": "Submitted an earlier patch that passed both checks.",
                        "generated_verification": public_check | {"disposition": "restored_checkpoint"},
                        "preservation_verification": old_tests | {"disposition": "restored_checkpoint"}}

    @wraps(submit_patch)
    def submit(ctx):
        observation = verify(ctx)
        if observation is None:
            return json.dumps(restore_checkpoint(ctx, json.loads(submit_patch(ctx))))
        diff, result = observation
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
                public_check_passed = reply.get("generated_verification", {}).get("status") == "checked"
                result = result | {"public_check_passed": public_check_passed}
                if warned.get(ctx) != diff:
                    ctx.submitted_patch, ctx.patch_submitted = before
                    warned[ctx] = diff
                    public_feedback = "The public issue check passed. " if public_check_passed else ""
                    return json.dumps({"status": "error", "error_type": "ExistingTestRegression",
                                       "error_message": public_feedback + "An existing test fails with this patch. "
                                       "Repair the regression. If the public issue requires this behavior change, "
                                       "submit the same patch again.",
                                       "details": {"diagnostic": result["diagnostic"]},
                                       "preservation_verification": result | {"disposition": "warned"}})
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
        if result.get("status") != "ok":
            return reply
        public_check = result.get("generated_verification", {})
        if command.strip() != "git diff --check" and public_check.get("status") != "checked":
            return reply
        observation = verify(ctx)
        if observation is None:
            return reply
        diff, verification = observation
        result["preservation_verification"] = verification
        if checkpoint_verified(public_check, verification, diff):
            checkpoints[ctx] = (diff, public_check, verification)
            result["message"] = "Saved this exact patch after it passed the public issue check and the original tests."
        if verification["status"] == "failed":
            result["message"] = "The patch breaks an existing test. Fix the regression and rerun the check."
        return json.dumps(result)

    return submit, command
