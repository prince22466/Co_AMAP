"""Issue verification at the native SWE-gemma edit and submit entry points."""

import ast
import json
import re
import shlex
import symtable
import warnings
from collections import Counter, OrderedDict
from contextlib import aclosing, contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from textwrap import dedent
from weakref import WeakKeyDictionary, WeakSet

from submission_verification import repair_context


_EDIT_PUBLIC_ISSUE = ContextVar("edit_public_issue", default="")
_EDIT_RECOVERY = ContextVar("edit_recovery", default=None)
LINE_REF = re.compile(r"@lines:(\d{1,6})-(\d{1,6}):([0-9a-f]{16})")


def requested_method_replacement(issue, owner, removed, added):
    text = issue.replace("`", "")
    old = rf"\b{re.escape(owner)}\.{re.escape(removed)}(?:\(\))?(?!\w|\.\w)"
    for new in added:
        replacement = rf"(?:{re.escape(owner)}\.|\.)?{re.escape(new)}(?:\(\))?(?!\w|\.\w)"
        if re.search(rf"{old}\s*(?:->|→|\bto\b)\s*{replacement}", text, re.IGNORECASE):
            return True
    return False


def _is_ignored_method_decorator(decorator):
    if isinstance(decorator, ast.Name):
        return decorator.id == "overload"
    if isinstance(decorator, ast.Attribute):
        return decorator.attr in {"overload", "setter", "deleter"}
    return False


def _is_overload_decorator(decorator):
    return (isinstance(decorator, ast.Name) and decorator.id == "overload") or (
        isinstance(decorator, ast.Attribute) and decorator.attr == "overload"
    )


def compiler_check(source, path):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.filterwarnings("always", message="assertion is always true", category=SyntaxWarning)
        compile(source, path, "exec")
    lines = source.splitlines()
    return [(warning.lineno, lines[warning.lineno - 1].strip()) for warning in recorded
            if str(warning.message).startswith("assertion is always true") and 1 <= warning.lineno <= len(lines)]


def new_method_shadowing(original, candidate):
    """Find a method newly defined more than once in the same class."""
    def counts(source):
        definitions = {}
        for cls in ast.walk(ast.parse(source)):
            if not isinstance(cls, ast.ClassDef):
                continue
            methods = Counter(
                node.name for node in cls.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not any(_is_ignored_method_decorator(d) for d in node.decorator_list)
                and (args := node.args.posonlyargs + node.args.args)
                and args[0].arg in {"self", "cls"}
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


def accidental_deletion_guard(original, candidate, issue=""):
    """Detect accidental removal of an existing method or __init__ attribute when adding a new method."""
    def class_map(source):
        classes = {}
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ClassDef):
                classes.setdefault(node.name, node)
        return classes

    def self_attrs(init_node):
        attrs = set()
        if init_node is None:
            return attrs
        for node in ast.walk(init_node):
            targets = ()
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = (node.target,)
            for tgt in targets:
                if (isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"):
                    attrs.add(tgt.attr)
        return attrs

    try:
        before_cls, after_cls = class_map(original), class_map(candidate)
    except (SyntaxError, RecursionError):
        return None
    for cname, bnode in before_cls.items():
        anode = after_cls.get(cname)
        if anode is None:
            continue
        bmethods = {n.name: n for n in bnode.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        amethods = {n.name: n for n in anode.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        added = set(amethods) - set(bmethods)
        if not added:
            continue
        removed = {name for name in set(bmethods) - set(amethods)
                   if not requested_method_replacement(issue, cname, name, added)}
        if removed:
            return (f"This edit removes existing method {cname}.{next(iter(sorted(removed)))} "
                    f"while adding {cname}.{next(iter(sorted(added)))}.")
        if "__init__" in bmethods and "__init__" in amethods:
            removed_attrs = self_attrs(bmethods["__init__"]) - self_attrs(amethods["__init__"])
            if removed_attrs:
                return (f"This edit deletes self.{next(iter(sorted(removed_attrs)))} in {cname}.__init__ "
                        f"while adding {cname}.{next(iter(sorted(added)))}.")
    return None


def duplicate_adjacent_statement(original, candidate):
    """Find a newly introduced adjacent duplicate statement inside any block."""
    stmt_types = (ast.If, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return, ast.Raise, ast.Assert, ast.Expr)

    def counts(source):
        found = Counter()
        lines = {}
        for node in ast.walk(ast.parse(source)):
            for field in ("body", "orelse", "finalbody"):
                stmts = getattr(node, field, None)
                if not isinstance(stmts, list):
                    continue
                for prev, curr in zip(stmts, stmts[1:]):
                    if not isinstance(prev, stmt_types) or type(prev) is not type(curr):
                        continue
                    if isinstance(prev, ast.Expr) and isinstance(prev.value, ast.Constant):
                        continue
                    dumped = ast.dump(prev, include_attributes=False)
                    if dumped == ast.dump(curr, include_attributes=False):
                        found[dumped] += 1
                        lines.setdefault(dumped, curr.lineno)
        return found, lines

    try:
        before, _ = counts(original)
        after, lines = counts(candidate)
    except (SyntaxError, RecursionError):
        return None
    for dumped, count in after.items():
        if count > before.get(dumped, 0):
            return lines[dumped]
    return None


def find_overload_mismatches(source):
    """Return @overload parameter names missing on the corresponding implementation."""
    mismatches = []
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError):
        return mismatches

    def check_scope(stmts, prefix):
        grouped = {}
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                grouped.setdefault(node.name, []).append(node)
        for name, nodes in grouped.items():
            overloads = [n for n in nodes if any(_is_overload_decorator(d) for d in n.decorator_list)]
            impls = [n for n in nodes if not any(_is_overload_decorator(d) for d in n.decorator_list)]
            if not overloads or not impls:
                continue
            impl = impls[-1]
            if impl.args.kwarg is not None:
                continue
            impl_params = {a.arg for a in (impl.args.posonlyargs + impl.args.args + impl.args.kwonlyargs)}
            overload_params = set()
            for ov in overloads:
                overload_params.update(
                    a.arg for a in (ov.args.posonlyargs + ov.args.args + ov.args.kwonlyargs)
                    if a.arg not in {"self", "cls", "_"}
                )
            missing = sorted(overload_params - impl_params)
            if missing:
                qual = f"{prefix}.{name}" if prefix else name
                mismatches.append((qual, impl.lineno, tuple(missing)))

    check_scope(tree.body, "")
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            check_scope(node.body, node.name)
    return mismatches


def overload_mismatch_notice(original, candidate):
    before = {(qual, missing) for qual, _, missing in find_overload_mismatches(original)}
    for qual, line, missing in find_overload_mismatches(candidate):
        if (qual, missing) not in before:
            return {
                "symbol": qual,
                "implementation_line": line,
                "missing_parameters": list(missing),
                "message": (f"{qual} implementation at line {line} is missing @overload parameter(s) "
                            f"{', '.join(missing)}; update the implementation signature too."),
            }
    return None


def narrowed_replacement(content, old_string, new_string):
    """Trim stale outer context around an exact, uniquely anchored edit."""
    old, new = old_string.splitlines(keepends=True), new_string.splitlines(keepends=True)
    prefix = 0
    while prefix < min(len(old), len(new)) and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(old), len(new)) - prefix and old[-suffix - 1] == new[-suffix - 1]:
        suffix += 1
    if not prefix or not suffix or max(prefix, suffix) <= 2:
        return None
    left, right = max(0, prefix - 2), max(0, suffix - 2)
    expected = "".join(old[left:len(old) - right]).removesuffix("\n")
    updated = "".join(new[left:len(new) - right]).removesuffix("\n")
    if not (old[prefix - 1].strip() and old[-suffix].strip()) or len(expected.strip()) < 24:
        return None
    pattern = rf"(?m)^{re.escape(expected)}$"
    if content.count(expected) == 1 and re.search(pattern, content):
        return expected, updated
    return None


def repaired_condition_header(content, old_string, new_string):
    """Recover a malformed end to a uniquely identified if/while header."""
    requested = old_string.splitlines()
    if not 2 <= len(requested) <= 8 or len(requested[0].strip()) < 28 or not re.match(r"\s*(if|while) ", requested[0]):
        return None
    stale_tail = requested[-1].rstrip()
    if not stale_tail.endswith(('",', "',")):
        return None
    try:
        proposed, = ast.parse(dedent(new_string).rstrip() + "\n    pass\n").body
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return None
    if not isinstance(proposed, (ast.If, ast.While)) or proposed.orelse or len(proposed.body) != 1:
        return None
    original_indent = re.match(r"[ \t]*", requested[0])[0]
    replacement_indent = re.match(r"[ \t]*", new_string)[0]
    if not isinstance(proposed.body[0], ast.Pass) or original_indent != replacement_indent:
        return None
    lines = content.splitlines()
    matches = []
    for node in ast.walk(tree):
        if type(node) is not type(proposed):
            continue
        start, stop = node.lineno - 1, node.body[0].lineno - 1
        if not len(requested) <= stop - start <= len(requested) + 2:
            continue
        actual = lines[start:stop]
        if actual[:len(requested) - 1] != requested[:-1] or not actual[-1].endswith(":"):
            continue
        boundary = len(requested) - 1
        if (actual[boundary].rstrip() == stale_tail[:-2]
                and all(re.fullmatch(r"\s*[)\]}:]+", line) for line in actual[boundary + 1:])):
            matches.append("\n".join(actual))
    if len(matches) == 1 and content.count(matches[0]) == 1:
        return matches[0], new_string.removesuffix("\n")
    return None


def line_reference(content, start, end):
    stamp = sha256(f"{start}:{end}\n{content}".encode()).hexdigest()[:16]
    return f"@lines:{start}-{end}:{stamp}"


def referenced_replacement(content, reference, replacement):
    start, end = map(int, reference.groups()[:2])
    lines = content.splitlines(keepends=True)
    if not 1 <= start <= end <= min(start + 35, len(lines)):
        raise ValueError("The source range is invalid. Reread the target section.")
    if reference[0] != line_reference(content, start, end):
        raise ValueError("The source range is stale. Use a fresh exact old_string from the current file.")
    old = "".join(lines[start - 1:end]).removesuffix("\n")
    if not old.strip() or len(old) > 3_600:
        raise ValueError("The source range is too large or empty. Use a smaller exact replacement.")
    replacement = replacement.removesuffix("\n")
    for padding in range(7):
        before = "".join(lines[max(0, start - 1 - padding):start - 1])
        after = "".join(lines[end:min(end + padding, len(lines))])
        final_newline = "\n" if after and lines[end - 1].endswith("\n") else ""
        exact = before + old + final_newline + after
        if content.count(exact) == 1:
            return exact, before + replacement + final_newline + after
    raise ValueError("The selected range still needs more unique surrounding source.")


def exact_edit_choices(content, old_string):
    """Offer separately named locations when an exact multiline edit is ambiguous."""
    old = old_string.removesuffix("\n")
    if not 1 <= len(old.splitlines()) <= 36 or not old.strip() or len(old) > 3_600:
        return []
    matches = list(re.finditer(rf"(?m)^{re.escape(old)}$", content))
    if not 2 <= len(matches) <= 5:
        return []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    owners = []

    def definitions(node, scope=""):
        for item in ast.iter_child_nodes(node):
            if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = scope + item.name
                owners.append((item.lineno, item.end_lineno, name))
                definitions(item, name + ".")
            else:
                definitions(item, scope)

    definitions(tree)
    choices = []
    for match in matches:
        start = content.count("\n", 0, match.start()) + 1
        end = start + old.count("\n")
        scopes = [(last - first, name) for first, last, name in owners if first <= start <= end <= last]
        owner = min(scopes)[1] if scopes else "module scope"
        choices.append(f"{owner} (lines {start}-{end}): old_string={line_reference(content, start, end)}")
    return choices


def guarded_editor(apply_replacement):
    """Check the actual replacement result before SWE-gemma copies it back."""
    @wraps(apply_replacement)
    def apply(content, old_string, new_string, filepath="file", allow_multiple=False):
        recovered = None
        if not allow_multiple and filepath.endswith(".py") and (reference := LINE_REF.fullmatch(old_string)):
            old_string, new_string = referenced_replacement(content, reference, new_string)
            recovered = "selected_source_range"
        try:
            candidate = apply_replacement(content, old_string, new_string, filepath, allow_multiple)
        except ValueError as error:
            narrowed = None
            if (filepath.endswith(".py") and not allow_multiple and old_string not in content
                    and "old_string not found" in str(error)):
                narrowed = narrowed_replacement(content, old_string, new_string)
                recovered = "exact_inner_change"
                if narrowed is None:
                    narrowed = repaired_condition_header(content, old_string, new_string)
                    recovered = "complete_condition_header"
            choices = exact_edit_choices(content, old_string) if filepath.endswith(".py") and not allow_multiple else []
            if narrowed:
                candidate = apply_replacement(content, *narrowed, filepath, False)
            elif choices:
                raise ValueError(f"{error}\nChoose the function or class intended by the issue. Retry edit_file with "
                                 "its old_string reference and the same new_string.\n" + "\n".join(choices)) from error
            elif context := repair_context(filepath, content, old_string):
                raise ValueError(
                    f"{error}\nUse these exact current lines {context['start_line']}-{context['end_line']}:\n"
                    f"{context['content']}"
                ) from error
            else:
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
            if re.search(r"^\+[ \t]+(?:async )?def [A-Za-z_]\w*\(", candidate.diff, re.MULTILINE):
                if method := new_method_shadowing(content, candidate.new_content):
                    raise ValueError(f"Candidate rejected before writing {filepath}. This would shadow {method}. "
                                     "Edit the existing method definition.")
                if deletion := accidental_deletion_guard(content, candidate.new_content, _EDIT_PUBLIC_ISSUE.get()):
                    raise ValueError(f"Candidate rejected before writing {filepath}. {deletion} "
                                     "Insert the new method alongside existing code instead of replacing it.")
            if dup_line := duplicate_adjacent_statement(content, candidate.new_content):
                raise ValueError(f"Candidate rejected before writing {filepath} at line {dup_line}: "
                                 "duplicate consecutive statement already present in file.")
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
            report = _EDIT_RECOVERY.get()
            if recovered and report is not None:
                report.append(recovered)
        return candidate

    return apply


REPEATED_EDIT = "This replacement already failed on unchanged source. Reread the target and revise."
ALREADY_APPLIED_EDIT = "This exact replacement already produced the current file. Continue with the next change or test it."


def identical_edit_failure_key(call_content, response_content):
    if call_content.role != "model" or response_content.role != "user":
        return None
    calls = call_content.parts or ()
    responses = response_content.parts or ()
    if len(calls) != 1 or len(responses) != 1:
        return None
    call = calls[0].model_dump(exclude_none=True, exclude_defaults=True)
    reply = responses[0].model_dump(exclude_none=True, exclude_defaults=True)
    if set(call) != {"function_call"} or set(reply) != {"function_response"}:
        return None
    call, reply = call["function_call"], reply["function_response"]
    if "parts" in reply and reply["parts"] == []:
        reply = {key: value for key, value in reply.items() if key != "parts"}
    if set(call) != {"args", "id", "name"} or set(reply) != {"response", "id", "name"}:
        return None
    if call["name"] != "edit_file" or reply["name"] != "edit_file" or not call["id"] or call["id"] != reply["id"]:
        return None
    payload = reply["response"]
    if not isinstance(payload, dict):
        return None
    if set(payload) == {"result"} and isinstance(payload["result"], str):
        try:
            diagnostic = json.loads(payload["result"])
        except ValueError:
            return None
    else:
        diagnostic = payload
    if (not isinstance(diagnostic, dict) or set(diagnostic) != {"status", "error_type", "error_message"}
            or diagnostic["status"] != "error" or diagnostic["error_type"] != "FileEditError"
            or diagnostic["error_message"] not in (REPEATED_EDIT, ALREADY_APPLIED_EDIT)):
        return None
    return call["args"], payload


def compact_repeated_edit_history(contents):
    """Keep the first and latest complete pair in an identical no-op edit run."""
    kept = []
    previous = None
    repeats = 0
    index = 0
    while index < len(contents):
        call = contents[index]
        response = contents[index + 1] if index + 1 < len(contents) else None
        key = identical_edit_failure_key(call, response) if response is not None else None
        if key is None:
            kept.append(call)
            index += 1
            previous, repeats = None, 0
            continue
        repeats = repeats + 1 if key == previous else 1
        if repeats > 2:
            kept[-2:] = [call, response]
        else:
            kept.extend((call, response))
        previous = key
        index += 2
    return kept if len(kept) < len(contents) else contents


@contextmanager
def compact_model_history(model_class):
    """Change only the request copy sent to the model for this evaluation."""
    active = ContextVar("compact_edit_history", default=False)
    original = model_class.generate_content_async

    @wraps(original)
    async def generate(model, llm_request, *args, **kwargs):
        if active.get() and not (llm_request.cache_metadata or llm_request.previous_interaction_id):
            history = compact_repeated_edit_history(llm_request.contents)
            if history is not llm_request.contents:
                llm_request = llm_request.model_copy(update={"contents": history})
        async with aclosing(original(model, llm_request, *args, **kwargs)) as stream:
            async for response in stream:
                yield response

    model_class.generate_content_async = generate
    scope = active.set(True)
    try:
        yield
    finally:
        active.reset(scope)
        if model_class.generate_content_async is generate:
            model_class.generate_content_async = original


def compact_failed_replacements(apply_replacement, *, repeat_recovery=False):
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
            diagnostic, count = failures[key]
            failures[key] = (diagnostic, count + 1)
            if repeat_recovery and count == 2:
                raise ValueError("The last two identical replacements changed no source. Take a different next action. "
                                 "Select an explicit source range below when offered. Otherwise, read the current "
                                 "target and make a smaller replacement.\n" + diagnostic[:2_400])
            raise ValueError(REPEATED_EDIT)
        try:
            result = apply_replacement(content, old_string, new_string, filepath, allow_multiple)
        except ValueError as error:
            failures[key] = (str(error) if repeat_recovery else "", 1)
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


def removed_import_notice(original, candidate):
    """Report references to a removed module import using Python's lexical scopes."""
    try:
        tree = ast.parse(original)
        module = symtable.symtable(candidate, "<candidate>", "exec")
    except SyntaxError:
        return None
    imported = {alias.asname or alias.name.split(".")[0]
                for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    if not imported or re.search(r"(?m)^\s*from\s+\S+\s+import\s+\*|\bexec\s*\(", candidate):
        return None
    scopes = [module]
    for scope in scopes:
        scopes.extend(scope.get_children())
    rebound = {symbol.get_name() for scope in scopes for symbol in scope.get_symbols()
               if symbol.is_global() and (symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace())}
    missing = imported - rebound
    if not missing:
        return None
    for scope in scopes:
        for symbol in scope.get_symbols():
            name = symbol.get_name()
            if name in missing and symbol.is_global() and symbol.is_referenced():
                return {"symbol": name, "line": max(1, scope.get_lineno()),
                        "message": f"{name} lost its module import but is still used in {scope.get_name()}. "
                                   "Update the remaining use or restore the import before submitting."}
    return None


def scope_edit_feedback(apply_replacement, edit_file, *, check_direct_exits=False):
    current_edit = ContextVar("current_edit", default=None)
    sessions = WeakKeyDictionary()

    @wraps(edit_file)
    def edit(ctx, *args, **kwargs):
        editor = sessions.get(ctx)
        if editor is None:
            editor = sessions[ctx] = compact_failed_replacements(apply_replacement, repeat_recovery=True)
        findings = []
        overload_findings = []
        import_findings = []
        recovery_findings = []
        scope = current_edit.set((editor, findings, overload_findings, import_findings))
        recovery_scope = _EDIT_RECOVERY.set(recovery_findings)
        issue_scope = _EDIT_PUBLIC_ISSUE.set(getattr(getattr(ctx, "task", None), "problem_statement", ""))
        try:
            raw = literal_guard_feedback(ctx, edit_file(ctx, *args, **kwargs))
            if (findings or overload_findings or import_findings or recovery_findings) and isinstance(raw, str):
                reply = json.loads(raw)
                if reply.get("status") == "ok":
                    if findings:
                        reply["source_control_flow"] = findings[0]
                    if overload_findings:
                        reply["overload_signature_warning"] = overload_findings[0]
                    if import_findings:
                        reply["removed_import_warning"] = import_findings[0]
                    if recovery_findings:
                        reply["edit_source_recovery"] = recovery_findings[0]
                    return json.dumps(reply)
            return raw
        finally:
            _EDIT_PUBLIC_ISSUE.reset(issue_scope)
            _EDIT_RECOVERY.reset(recovery_scope)
            current_edit.reset(scope)

    @wraps(apply_replacement)
    def apply(content, old_string, new_string, filepath="file", allow_multiple=False):
        invocation = current_edit.get()
        editor, findings, overload_findings, import_findings = invocation or (apply_replacement, None, None, None)
        result = editor(content, old_string, new_string, filepath, allow_multiple)
        if (check_direct_exits and findings is not None and filepath.endswith(".py")
                and re.search(r"^\+[ \t]*(return|raise)\b", result.diff, re.MULTILINE)):
            if notice := direct_exit_notice(content, result.new_content):
                findings.append({"path": filepath, **notice})
        if (overload_findings is not None and filepath.endswith(".py")
                and "@overload" in content and result.new_content != content):
            if notice := overload_mismatch_notice(content, result.new_content):
                overload_findings.append({"path": filepath, **notice})
        if (import_findings is not None and filepath.endswith(".py")
                and re.search(r"^-(?:[ \t]*(?:from\b|import\b)|[ \t]+[A-Za-z_]\w*,[ \t]*$)",
                              getattr(result, "diff", ""), re.M)):
            if notice := removed_import_notice(content, result.new_content):
                import_findings.append({"path": filepath, **notice})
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
    shared_attempted = WeakSet()
    if source_locations:
        from issue_source_hints import attach_locations_once, issue_source_locator, source_hints

        locate_source = issue_source_locator()
        guided_read_file = source_hints(read_file, locate_source, inline_definitions=inline_issue_definitions,
                                        attempted=shared_attempted)
    if compact_read_retries:
        from issue_source_hints import repeated_read_outlines

        guided_read_file = repeated_read_outlines(guided_read_file)
    if synthesizer is None:
        guarded = guarded_submit(submit, sources, strip_protected_files_from_patch)
    else:
        from generated_contract_verification import generated_hooks, public_example_on_read

        guarded, checked_command = generated_hooks(submit, checked_command, synthesizer, strip_protected_files_from_patch,
                                                   locate_source=locate_source, ground_api=ground_generated_checks)
        if ground_generated_checks:
            guided_read_file = public_example_on_read(guided_read_file)
    if preserve_tests:
        from existing_test_verification import preservation_hooks

        guarded, checked_command = preservation_hooks(guarded, checked_command, strip_protected_files_from_patch)
    if source_locations and locate_source is not None:
        base_checked_command = checked_command

        @wraps(base_checked_command)
        def location_aware_command(ctx, command):
            raw = base_checked_command(ctx, command)
            if ctx not in shared_attempted and isinstance(raw, str):
                try:
                    reply = json.loads(raw)
                except ValueError:
                    return raw
                if reply.get("status") == "ok" and attach_locations_once(ctx, reply, locate_source, attempted=shared_attempted):
                    return json.dumps(reply)
            return raw

        checked_command = location_aware_command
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
        if compact_retries:
            from google.adk.models.lite_llm import LiteLlm

        with compact_model_history(LiteLlm) if compact_retries else nullcontext():
            yield
    finally:
        edit.apply_replacement = apply
        workspace.edit_file = edit_file
        workspace.read_file = read_file
        execution.submit_patch = submit
        execution.run_command = run_command
