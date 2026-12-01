"""Issue verification at the native SWE-gemma edit and submit entry points."""

import ast
import json
import re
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


def new_method_shadowing(original, candidate):
    """Find an ordinary method newly defined more than once in the same class."""
    def counts(source):
        definitions = {}
        for cls in ast.parse(source).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            methods = Counter(
                node.name for node in cls.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not node.decorator_list
                and not node.name.startswith("_")
                and (args := node.args.posonlyargs + node.args.args)
                and args[0].arg == "self"
            )
            for name, count in methods.items():
                qualified = f"{cls.name}.{name}"
                definitions[qualified] = max(count, definitions.get(qualified, 0))
        return definitions

    try:
        before, after = counts(original), counts(candidate)
    except (SyntaxError, RecursionError):
        return None
    return next((name for name, count in after.items() if count > max(1, before.get(name, 0))), None)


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
            if re.search(r"^\+[ \t]+(?:async )?def [A-Za-z]\w*\(", candidate.diff, re.MULTILINE):
                if method := new_method_shadowing(content, candidate.new_content):
                    raise ValueError(f"Candidate rejected before writing {filepath}. This would shadow {method}. "
                                     "Edit the existing method definition.")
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
        if key in applied:
            applied.move_to_end(key)
            raise ValueError(ALREADY_APPLIED_EDIT)
        if key in failures:
            failures.move_to_end(key)
            raise ValueError(failures[key])
        try:
            result = apply_replacement(content, old_string, new_string, filepath, allow_multiple)
        except ValueError:
            failures[key] = REPEATED_EDIT
            if len(failures) > 32:
                failures.popitem(last=False)
            raise
        if result.new_content != content:
            outcome = (sha256(result.new_content.encode()).digest(), *key[1:])
            applied[outcome] = None
            applied.move_to_end(outcome)
            if len(applied) > 32:
                applied.popitem(last=False)
        return result

    return apply


def direct_exit_notice(original, candidate):
    def statements(source):
        reachable, unreachable = set(), []

        def visit(node, scope):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = (*scope, node.name)
            for _, value in ast.iter_fields(node):
                if isinstance(value, list) and value and all(isinstance(item, ast.stmt) for item in value):
                    exit_statement = None
                    for child in value:
                        fingerprint = (scope, ast.dump(child, include_attributes=False))
                        if exit_statement is not None:
                            unreachable.append((fingerprint, exit_statement, child.lineno))
                        else:
                            reachable.add(fingerprint)
                            visit(child, scope)
                            if isinstance(child, (ast.Return, ast.Raise)):
                                exit_statement = child
                elif isinstance(value, list):
                    for child in value:
                        if isinstance(child, ast.AST):
                            visit(child, scope)
                elif isinstance(value, ast.AST):
                    visit(value, scope)

        visit(ast.parse(source), ())
        return reachable, unreachable

    try:
        before, _ = statements(original)
        after, unreachable = statements(candidate)
    except (SyntaxError, RecursionError):
        return None
    for fingerprint, terminator, line in unreachable:
        if fingerprint in before and fingerprint not in after:
            return {"scope": ".".join(fingerprint[0]), "exit_line": terminator.lineno,
                    "statement_line": line, "exit_kind": type(terminator).__name__.lower(),
                    "message": "The unconditional exit makes a statement from the original source unreachable."}
    return None


def projection_mismatch(example, comparison, previous):
    left = comparison.left
    try:
        expected = ast.literal_eval(comparison.comparators[0])
        if expected != example:
            return None
        if isinstance(left, ast.Name):
            assign, = ast.parse(previous).body
            if (not isinstance(assign, ast.Assign) or len(assign.targets) != 1
                    or not isinstance(assign.targets[0], ast.Name) or assign.targets[0].id != left.id):
                return None
            left = assign.value
        if (isinstance(left, ast.Subscript) and isinstance(left.value, ast.Name)
                and isinstance(left.slice, ast.Constant) and type(left.slice.value) is int):
            field = example[left.slice.value]
            if field != expected:
                return {"example_type": type(example).__name__, "projected_type": type(field).__name__,
                        "message": f"If {left.value.id[:80]} holds the public example, the indexed value "
                                   "does not equal the whole example."}
    except (SyntaxError, ValueError, IndexError):
        pass
    return None


def issue_literal_guard_notice(issue, diff):
    """Compare a new guard with one concrete collection shown in the public issue."""
    examples = {}
    for snippet in re.findall(r"`([\[(][^`\r\n]{0,140}[\])])`", issue[:3_800]):
        try:
            literal = ast.literal_eval(snippet)
        except (SyntaxError, ValueError):
            continue
        if isinstance(literal, (tuple, list)):
            examples[repr(literal)] = literal
    if len(examples) != 1:
        return None
    example, = examples.values()
    kind, actual = type(example).__name__, len(example)
    line = 0
    previous = ""
    for entry in diff.splitlines():
        if hunk := re.match(r"^@@ .* \+(\d+)(?:,\d+)? @@", entry):
            line = int(hunk[1]) - 1
            previous = ""
            continue
        if not entry.startswith((" ", "+")) or entry.startswith("+++ "):
            continue
        line += 1
        current = entry[1:]
        text = current.strip()
        adjacent, previous = previous, current
        if not entry.startswith("+") or not text.startswith("if "):
            continue
        try:
            guard = ast.parse(text + "\n    pass").body[0].test
        except (SyntaxError, AttributeError):
            continue
        parts = guard.values if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And) else [guard]
        indent = current[:len(current) - len(current.lstrip())]
        adjacent_indent = adjacent[:len(adjacent) - len(adjacent.lstrip())]
        preceding = adjacent.strip() if indent == adjacent_indent else ""
        for comparison in parts:
            if (not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1
                    or not isinstance(comparison.ops[0], ast.Eq)):
                continue
            call, bound = comparison.left, comparison.comparators[0]
            if mismatch := projection_mismatch(example, comparison, preceding):
                return {"line": line, **mismatch}
            if (not isinstance(bound, ast.Constant)
                    or type(bound.value) is not int or bound.value == actual or not isinstance(call, ast.Call)
                    or not isinstance(call.func, ast.Name) or call.func.id != "len" or call.keywords
                    or len(call.args) != 1 or not isinstance(call.args[0], ast.Name)):
                continue
            name = call.args[0].id[:80]
            return {"line": line, "example_length": actual, "guard_length": bound.value,
                    "message": f"If {name} holds the public issue's {kind}, this length check is false."}
    return None


def literal_guard_feedback(ctx, raw):
    issue = getattr(getattr(ctx, "task", None), "problem_statement", "")
    if not issue or not isinstance(raw, str) or "==" not in raw:
        return raw
    reply = json.loads(raw)
    if (reply.get("status") != "ok" or not reply.get("filepath", "").endswith(".py")
            or reply.get("is_truncated")):
        return raw
    notice = issue_literal_guard_notice(issue, reply.get("diff", ""))
    if notice is None:
        return raw
    reply["issue_literal_guard"] = notice
    return json.dumps(reply)


def scope_edit_feedback(apply_replacement, edit_file, *, check_direct_exits=False):
    current_edit = ContextVar("current_edit", default=None)
    sessions = WeakKeyDictionary()

    @wraps(edit_file)
    def edit(ctx, *args, **kwargs):
        editor = sessions.get(ctx)
        if editor is None:
            editor = sessions[ctx] = compact_failed_replacements(apply_replacement)
        findings = []
        scope = current_edit.set((editor, findings))
        try:
            raw = literal_guard_feedback(ctx, edit_file(ctx, *args, **kwargs))
            if findings and isinstance(raw, str):
                reply = json.loads(raw)
                if reply.get("status") == "ok":
                    reply["source_control_flow"] = findings[0]
                    return json.dumps(reply)
            return raw
        finally:
            current_edit.reset(scope)

    @wraps(apply_replacement)
    def apply(content, old_string, new_string, filepath="file", allow_multiple=False):
        invocation = current_edit.get()
        editor, findings = invocation or (apply_replacement, None)
        result = editor(content, old_string, new_string, filepath, allow_multiple)
        if (check_direct_exits and findings is not None and filepath.endswith(".py")
                and re.search(r"^\+[ \t]*(return|raise)\b", result.diff, re.MULTILINE)):
            if notice := direct_exit_notice(content, result.new_content):
                findings.append({"path": filepath, **notice})
        return result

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
def native_policy(sources, synthesizer=None, *, compact_retries=False, preserve_tests=False, source_locations=False,
                  compact_read_retries=False, ground_generated_checks=False, inline_issue_definitions=False):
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
        guided_read_file = source_hints(read_file, locate_source, inline_definitions=inline_issue_definitions)
    if compact_read_retries:
        from issue_source_hints import repeated_read_outlines

        guided_read_file = repeated_read_outlines(guided_read_file)
    if synthesizer is None:
        guarded = guarded_submit(submit, sources, strip_protected_files_from_patch)
    else:
        from generated_contract_verification import generated_hooks

        guarded, checked_command = generated_hooks(submit, checked_command, synthesizer, strip_protected_files_from_patch,
                                                   locate_source=locate_source, ground_api=ground_generated_checks)
    if preserve_tests:
        from existing_test_verification import preservation_hooks

        guarded, checked_command = preservation_hooks(guarded, checked_command, strip_protected_files_from_patch)
    execute_guarded = budget_gated(count_tool_call=False)(guarded)
    safe_edit = guarded_editor(apply)
    if compact_retries:
        safe_edit, scoped_edit_file = scope_edit_feedback(safe_edit, edit_file, check_direct_exits=True)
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
