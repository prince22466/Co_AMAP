"""Issue verification at the native SWE-gemma edit and submit entry points."""

import json
import shlex
import warnings
from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from weakref import WeakKeyDictionary

from submission_verification import repair_context


def compiler_check(source, path):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.filterwarnings("always", message="assertion is always true", category=SyntaxWarning)
        compile(source, path, "exec")
    lines = source.splitlines()
    return [(warning.lineno, lines[warning.lineno - 1].strip()) for warning in recorded
            if str(warning.message).startswith("assertion is always true") and 1 <= warning.lineno <= len(lines)]


def guarded_editor(apply_replacement):
    """Check the actual replacement result before SWE-gemma copies it back."""
    @wraps(apply_replacement)
    def apply(content, old_string, new_string, filepath="file", allow_multiple=False):
        try:
            candidate = apply_replacement(content, old_string, new_string, filepath, allow_multiple)
        except ValueError as error:
            if context := repair_context(filepath, content, old_string):
                raise ValueError(
                    f"{error}\nUse these exact current lines {context['start_line']}-{context['end_line']}:\n"
                    f"{context['content']}"
                ) from error
            raise
        if filepath.endswith(".py") and candidate.new_content != content:
            try:
                suspicious = compiler_check(candidate.new_content, filepath)
            except SyntaxError as error:
                message = f"Candidate rejected before writing {filepath} at line {error.lineno}: {error.msg}"
                if error.text:
                    message += f"\nRejected line: {error.text.rstrip()}"
                if context := repair_context(filepath, content, old_string):
                    message += (f"\nUse the current source at lines {context['start_line']}-{context['end_line']}:\n"
                                f"{context['content']}")
                raise ValueError(message) from error
            if suspicious:
                try:
                    existing = Counter(text for _, text in compiler_check(content, filepath))
                except SyntaxError:
                    existing = Counter()
                for line, statement in suspicious:
                    if existing[statement] == 0:
                        raise ValueError(f"Candidate rejected before writing {filepath} at line {line}: "
                                         "Python reports that this assertion is always true. "
                                         "Use assert condition, message without enclosing both in a tuple.")
                    existing[statement] -= 1
        return candidate

    return apply


REPEATED_EDIT = "This replacement already failed on unchanged source. Reread the target and revise."
ALREADY_APPLIED_EDIT = "This exact replacement already produced the current file. Continue with the next change or test it."


def compact_failed_replacements(apply_replacement):
    """Shorten repeats and identify retries of edits present in the exact current file."""
    failures = OrderedDict()
    applied = OrderedDict()

    @wraps(apply_replacement)
    def apply(content, old_string, new_string, filepath="file", allow_multiple=False):
        key = (sha256(content.encode()).digest(), filepath, old_string, new_string, bool(allow_multiple))
        if key in failures:
            failures.move_to_end(key)
            raise ValueError(failures[key])
        try:
            result = apply_replacement(content, old_string, new_string, filepath, allow_multiple)
        except ValueError:
            previous = key in applied
            failures[key] = ALREADY_APPLIED_EDIT if previous else REPEATED_EDIT
            if len(failures) > 32:
                failures.popitem(last=False)
            if previous:
                raise ValueError(ALREADY_APPLIED_EDIT) from None
            raise
        if result.new_content != content:
            outcome = (sha256(result.new_content.encode()).digest(), *key[1:])
            applied[outcome] = None
            applied.move_to_end(outcome)
            if len(applied) > 32:
                applied.popitem(last=False)
        return result

    return apply


def scope_edit_feedback(apply_replacement, edit_file):
    current_editor = ContextVar("current_editor", default=None)
    sessions = WeakKeyDictionary()

    @wraps(edit_file)
    def edit(ctx, *args, **kwargs):
        editor = sessions.get(ctx)
        if editor is None:
            editor = sessions[ctx] = compact_failed_replacements(apply_replacement)
        scope = current_editor.set(editor)
        try:
            return edit_file(ctx, *args, **kwargs)
        finally:
            current_editor.reset(scope)

    @wraps(apply_replacement)
    def apply(*args, **kwargs):
        editor = current_editor.get() or apply_replacement
        return editor(*args, **kwargs)

    return apply, edit


def probe_command(source):
    """Run the caller's fixed public-issue assertions from the candidate checkout."""
    runner = source + """
checks = [(name, check) for name, check in globals().items() if name.startswith("test_") and callable(check)]
assert checks, "Expected at least one public-issue assertion"
for name, check in checks:
    print("Checking " + name, flush=True)
    check()
print(str(len(checks)) + " issue checks passed")
"""
    compile(runner, "<issue check>", "exec")
    return "cd /workspace && PYTHONPATH=src:. python3 -c " + shlex.quote(runner)


def guarded_submit(submit_patch, sources, strip_protected):
    """Gate a development submission on the current source and its pinned issue check."""
    commands = {issue: probe_command(body) for issue, body in sources.items()}

    @wraps(submit_patch)
    def submit(ctx):
        command = commands.get(getattr(ctx.task, "instance_id", None))
        remaining = ctx.remaining_time_seconds if command else None
        if command is None or (remaining is not None and remaining < 5):
            return submit_patch(ctx)

        diff_command = "cd /workspace && git add -N . && (git diff --binary _swegemma_baseline 2>/dev/null || git diff --binary HEAD)"
        original = ctx.docker.exec(ctx.container_id, diff_command, timeout=5)
        if original.exit_code:
            return submit_patch(ctx)
        remaining = ctx.remaining_time_seconds
        if remaining is not None and remaining < 3:
            return submit_patch(ctx)
        check = ctx.docker.exec(ctx.container_id, command, timeout=min(20, int(remaining) - 2) if remaining else 20)
        diagnostic = (check.stdout + "\n" + check.stderr).strip()
        if check.exit_code or " issue checks passed" not in check.stdout:
            return json.dumps({"status": "error", "error_type": "IssueCheckFailed",
                               "error_message": "The issue check failed. Use the diagnostic, edit the source and submit again.",
                               "details": {"exit_code": check.exit_code, "diagnostic": diagnostic[-2_400:]}})

        expected = strip_protected(original.stdout, extra_protected_paths=list(ctx.task.test_files or ()))
        before = ctx.submitted_patch, ctx.patch_submitted
        reply = submit_patch(ctx)
        result = json.loads(reply)
        if result.get("status") == "ok" and ctx.submitted_patch != expected:
            ctx.submitted_patch, ctx.patch_submitted = before
            return json.dumps({"status": "error", "error_type": "SourceChangedDuringIssueCheck",
                               "error_message": "The submitted source differs from the checked source. Rerun verification."})
        result["issue_check"] = {"exit_code": check.exit_code, "summary": diagnostic[-400:]}
        return json.dumps(result)

    return submit


@contextmanager
def native_policy(sources, synthesizer=None, *, compact_retries=False, preserve_tests=False, source_locations=False):
    from swegemma import edit
    from swegemma.harness.verification import strip_protected_files_from_patch
    from swegemma.tools import execution, workspace
    from swegemma.tools.base import budget_gated

    apply, submit = edit.apply_replacement, execution.submit_patch
    run_command = checked_command = execution.run_command
    edit_file = scoped_edit_file = workspace.edit_file
    read_file = guided_read_file = workspace.read_file
    locate_source = None
    if source_locations:
        from issue_source_hints import issue_source_locator, source_hints

        locate_source = issue_source_locator()
        guided_read_file = source_hints(read_file, locate_source)
    if synthesizer is None:
        guarded = guarded_submit(submit, sources, strip_protected_files_from_patch)
    else:
        from generated_contract_verification import generated_hooks

        guarded, checked_command = generated_hooks(submit, checked_command, synthesizer, strip_protected_files_from_patch,
                                                   locate_source=locate_source)
    if preserve_tests:
        from existing_test_verification import preservation_hooks

        guarded, checked_command = preservation_hooks(guarded, checked_command, strip_protected_files_from_patch)
    execute_guarded = budget_gated(count_tool_call=False)(guarded)
    safe_edit = guarded_editor(apply)
    if compact_retries:
        safe_edit, scoped_edit_file = scope_edit_feedback(safe_edit, edit_file)
    edit.apply_replacement = safe_edit
    workspace.edit_file = scoped_edit_file
    workspace.read_file = guided_read_file
    execution.submit_patch = execute_guarded
    execution.run_command = checked_command
    try:
        yield
    finally:
        edit.apply_replacement = apply
        workspace.edit_file = edit_file
        workspace.read_file = read_file
        execution.submit_patch = submit
        execution.run_command = run_command
