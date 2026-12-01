"""Locate definitions named in the public issue in the current Python package."""

import json
import re
import shlex
from contextlib import nullcontext
from functools import wraps
from hashlib import sha256
from pathlib import PurePosixPath
from weakref import WeakKeyDictionary, WeakSet


LOCATOR = r"""
import ast, json, sys
from pathlib import Path

package, symbols, words = json.loads(sys.argv[1])
workspace = Path.cwd()
roots = [workspace / "src" / package, workspace / package]
root = next((path for path in roots if path.is_dir() and path.resolve().is_relative_to(workspace)), None)
if root is None:
    print("[]")
    raise SystemExit

definitions, filename_matches = {}, []
for path in sorted(root.rglob("*.py"))[:700]:
    if not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > 250_000:
        continue
    name = path.relative_to(workspace).as_posix()
    file_hint = {"path": name, "line": 1} if set(path.stem.lower().split("_")) & set(words) else None
    if file_hint is not None:
        filename_matches.append(file_hint)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        continue
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            locations = [(node.name, node)]
            if isinstance(node, ast.ClassDef):
                if file_hint is not None and node.name.lower() == path.stem.replace("_", "").lower():
                    file_hint.update(line=node.lineno, symbol=node.name)
                locations += [(node.name + "." + child.name, child) for child in node.body
                              if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for qualified, definition in locations:
                item = {"path": name, "line": definition.lineno, "symbol": qualified}
                if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)) and definition.end_lineno:
                    item["end_line"] = definition.end_lineno
                    body = definition.body[1:] if ast.get_docstring(definition) is not None else definition.body
                    if body and body[0].lineno - definition.lineno >= 28:
                        item["body_line"] = body[0].lineno
                definitions.setdefault(qualified, []).append(item)
                if qualified != definition.name:
                    definitions.setdefault(definition.name, []).append(item)

matches = []
for symbol in symbols:
    for location in definitions.get(symbol, ())[:3]:
        if location not in matches:
            matches.append(location)
if not matches:
    for left, right in zip(words, words[1:]):
        for location in definitions.get(left + "_" + right, ())[:3]:
            if location not in matches:
                matches.append(location)
print(json.dumps((matches or filename_matches[:2])[:5]))
"""


def issue_references(issue):
    """Prioritize code names written by the reporter and use the title for file matches."""
    text = re.sub(r"^\s*[-*] \[[ xX]\].*$", "", issue[:3_800], flags=re.MULTILINE)
    title = next((line for line in text.splitlines() if line.strip()), "")
    reference = r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*){0,2}"
    explicit = re.findall(rf"`({reference})(?:\(\))?`|\b({reference}\.[A-Za-z][A-Za-z0-9_]*)\(", text)
    paired = re.findall(r"`([A-Z][A-Za-z0-9]+)`[^.\n]{0,65}\bmethod `([a-z][A-Za-z0-9_]+)`", text)
    symbols = [f"{owner}.{name}" for owner, name in paired]
    symbols.extend(quoted or call for quoted, call in explicit)
    symbols.extend(re.findall(r"\b(?:[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]+)\b", title))
    words = [word for word in re.findall(r"[a-z][a-z0-9]{3,}", title.lower())
             if word not in {"fixes", "fixing", "preserve", "issue", "when", "from", "with"}]
    return list(dict.fromkeys(symbols))[:12], list(dict.fromkeys(words))[:10]


def issue_source_locator():
    cache = WeakKeyDictionary()

    def locate(ctx):
        if ctx in cache:
            return cache[ctx]
        remaining = ctx.remaining_time_seconds
        if remaining is not None and remaining < 6:
            return []
        package = ctx.task.repo.rsplit("/", 1)[-1].lower().replace("-", "_")
        symbols, words = issue_references(ctx.task.problem_statement)
        cache[ctx] = []
        if not re.fullmatch(r"[a-z][a-z0-9_]*", package) or not (symbols or words):
            return []
        parameters = shlex.quote(json.dumps([package, symbols, words]))
        command = "cd /workspace && python3 -c " + shlex.quote(LOCATOR) + " " + parameters
        found = ctx.docker.exec(ctx.container_id, command, timeout=4)
        if found.exit_code:
            return []
        try:
            matches = json.loads(found.stdout)
        except (TypeError, ValueError):
            return []
        if isinstance(matches, list):
            cache[ctx] = matches
        return cache[ctx]

    return locate


PEER_SIGNATURE = r"""
import ast, json, sys
from hashlib import sha256
from pathlib import Path

relative, names, start, stop, stamp = json.loads(sys.argv[1])
root = Path.cwd()
path = (root / relative).resolve()
if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 250_000:
    raise SystemExit(1)
source = path.read_text(encoding="utf-8")
if sha256("\n".join(source.splitlines()[start - 1:stop]).encode()).hexdigest() != stamp:
    raise SystemExit(1)
for owner in ast.parse(source).body:
    if not isinstance(owner, ast.ClassDef) or owner.name.lower() != path.stem.replace("_", "").lower():
        continue
    for method in owner.body:
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) or method.name not in names:
            continue
        if start <= method.lineno <= stop:
            continue
        symbol = f"{owner.name}.{method.name}"
        signature = f"{symbol}({ast.unparse(method.args)})"
        if method.returns is not None:
            signature += f" -> {ast.unparse(method.returns)}"
        if len(signature) <= 640:
            print(json.dumps({"symbol": symbol, "line": method.lineno, "signature": signature}))
            raise SystemExit
print("null")
"""


def peer_signature(ctx, path, methods, start, stop, content):
    if len(content.split("\n")) != stop - start + 1:
        return None
    parameters = shlex.quote(json.dumps([path, methods, start, stop, sha256(content.encode()).hexdigest()]))
    command = "cd /workspace && python3 -c " + shlex.quote(PEER_SIGNATURE) + " " + parameters
    try:
        found = ctx.docker.exec(ctx.container_id, command, timeout=4)
        if not found.exit_code:
            result = json.loads(found.stdout)
            if isinstance(result, dict):
                return result
    except (OSError, TimeoutError, TypeError, ValueError):
        pass
    return None


def source_hints(read_file, locate=None, *, inline_definitions=False):
    attempted = WeakSet()
    previewed = WeakSet()
    expanded = WeakKeyDictionary()
    peer_calls = WeakKeyDictionary()
    locate = locate or issue_source_locator()
    read_range = getattr(read_file, "__wrapped__", None)

    @wraps(read_file)
    def read(ctx, filepath, *args, **kwargs):
        raw = read_file(ctx, filepath, *args, **kwargs)
        if not filepath.endswith(".py"):
            return raw
        result = json.loads(raw)
        if result.get("status") != "ok":
            return raw
        start, stop = result.get("start_line"), result.get("end_line")
        path = result.get("filepath", filepath).removeprefix("./")
        locations = locate(ctx)
        changed = False
        remaining = ctx.remaining_time_seconds
        can_read_more = (read_range and isinstance(start, int) and isinstance(stop, int)
                         and (remaining is None or remaining >= 6))
        if ctx not in attempted:
            attempted.add(ctx)
            hints = [row for row in locations if row["path"] != path or start is None or stop is None
                     or not start <= row["line"] <= stop]
            if hints:
                result["issue_source_locations"] = hints[:3]
                changed = True
        if inline_definitions and can_read_more and ctx not in previewed:
            for location in locations[:3]:
                line, end = location["line"], location.get("end_line", 0)
                body = location.get("body_line", 0)
                if location["path"] != path:
                    continue
                short_definition = stop < line <= end < line + 52
                implementation = stop < body <= end
                if not (short_definition or implementation):
                    continue
                previewed.add(ctx)
                preview_start, preview_end = (line, end) if short_definition else (body, min(end, body + 17))
                symbol = location["symbol"]
                preview = json.loads(read_range(ctx, filepath, start_line=preview_start, end_line=preview_end))
                content = preview.get("content") or ""
                short = symbol.rsplit(".", 1)[-1]
                header = rf"\s*(?:async\s+)?def\s+{re.escape(short)}\s*\("
                if (preview.get("status") == "ok" and not preview.get("is_truncated")
                        and (preview.get("start_line"), preview.get("end_line")) == (preview_start, preview_end)
                        and 0 < len(content) <= 2_400 and (not short_definition or re.match(header, content))):
                    result["issue_definition_preview"] = {"symbol": symbol, "start_line": preview_start,
                                                          "end_line": preview_end, "content": content,
                                                          "excerpt": "definition" if short_definition else "implementation"}
                    expanded.setdefault(ctx, set()).add((path, symbol))
                    calls = re.findall(r"\bself\.([a-z][A-Za-z0-9_]*)\.([a-z][A-Za-z0-9_]*)\s*\(", content)
                    if calls:
                        peer_calls[ctx] = (PurePosixPath(path), calls[:6])
                    changed = True
                break

        if can_read_more and ctx in peer_calls:
            origin, calls = peer_calls[ctx]
            current = PurePosixPath(path)
            methods = [method for receiver, method in calls if receiver == current.stem]
            if current != origin and current.parent == origin.parent and methods:
                del peer_calls[ctx]
                found = peer_signature(ctx, path, methods, start, stop, result.get("content") or "")
                if found is not None:
                    result["issue_peer_signature"] = found
                    changed = True

        if can_read_more:
            source_lines = (result.get("content") or "").splitlines()
            shown = expanded.setdefault(ctx, set())
            for location in locations:
                line, end = location["line"], location.get("end_line", 0)
                if location["path"] != path or not start <= line <= stop < end or stop - start >= len(source_lines):
                    continue
                symbol = location["symbol"]
                short = symbol.rsplit(".", 1)[-1]
                key = (path, symbol)
                if key in shown or not re.match(rf"\s*(?:async\s+)?def\s+{re.escape(short)}\s*\(", source_lines[line - start]):
                    continue
                following = json.loads(read_range(ctx, filepath, start_line=stop, end_line=min(end, stop + 28)))
                following_lines = (following.get("content") or "").splitlines()
                if (following.get("status") == "ok" and following.get("start_line") == stop
                        and len(following_lines) > 1 and following_lines[0] == source_lines[stop - start]):
                    context = "\n".join(following_lines[1:])
                    if len(context) <= 2_400:
                        shown.add(key)
                        result["issue_definition_continuation"] = {"symbol": symbol, "start_line": stop + 1,
                                                                     "end_line": stop + len(following_lines) - 1,
                                                                     "content": context}
                        changed = True
                        break
        return json.dumps(result) if changed else raw

    return read


FILE_OUTLINE = r"""
import ast, json, sys
from hashlib import sha256
from pathlib import Path

relative, start, stop, total, expected = json.loads(sys.argv[1])
root = Path.cwd()
path = (root / relative).resolve()
if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 250_000:
    raise SystemExit(1)
source = path.read_text(encoding="utf-8", errors="replace")
lines = source.splitlines()
if len(lines) != total or sha256("\n".join(lines[start - 1:stop]).encode()).hexdigest() != expected:
    raise SystemExit(1)

declarations = ast.parse(source).body
classes = [node for node in declarations if isinstance(node, ast.ClassDef)]
file_name = path.stem.lower().replace("_", "")
primary = next((node for node in classes if node.name.lower() == file_name), None)
outline = [(node.name, node) for node in classes if node.lineno > stop][:6]
if primary:
    methods = [(primary.name + "." + child.name, child) for child in primary.body
               if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.lineno > stop
               and (child.name == "__init__" or not child.name.startswith("_"))]
    outline.extend(methods[:6])
if not outline:
    outline = [(node.name, node) for node in declarations
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno > stop][:6]
print(json.dumps([{"symbol": name, "line": node.lineno, "end_line": node.end_lineno}
                  for name, node in outline if len(name) <= 120]))
"""


def repeated_read_outlines(read_file):
    """Use a short definition outline for consecutive unchanged reads of a long Python range."""
    previous = WeakKeyDictionary()

    def outline_response(ctx, filepath, raw):
        prior = previous.pop(ctx, None)
        if not filepath.endswith(".py"):
            return raw
        result = json.loads(raw)
        content = result.get("content") or ""
        start, stop, total = (result.get(name) for name in ("start_line", "end_line", "total_lines"))
        remaining = ctx.remaining_time_seconds
        if (result.get("status") != "ok" or len(content) < 500
                or not all(isinstance(line, int) for line in (start, stop, total))
                or not 1 <= start <= stop < total or (remaining is not None and remaining < 6)):
            return raw
        call = ctx.tool_calls
        stamp = sha256(content.encode()).hexdigest()
        scope = (result.get("filepath", filepath), start, stop, total, stamp)
        if prior is None or prior[0] != scope or call != prior[1] + 1:
            previous[ctx] = (scope, call, call, None)
            return raw

        _, _, first, outline = prior
        if outline is None:
            parameters = shlex.quote(json.dumps(scope))
            command = "cd /workspace && python3 -c " + shlex.quote(FILE_OUTLINE) + " " + parameters
            scanned = ctx.docker.exec(ctx.container_id, command, timeout=4)
            outline = []
            if scanned.exit_code == 0:
                try:
                    definitions = json.loads(scanned.stdout)
                    if isinstance(definitions, list):
                        outline = definitions
                except (TypeError, ValueError):
                    pass
        previous[ctx] = (scope, call, first, outline)
        if not outline or any(result.get(key) for key in ("issue_definition_continuation", "issue_definition_preview",
                                                          "issue_source_locations", "issue_peer_signature")):
            return raw
        del result["content"]
        result["repeated_read_outline"] = {
            "first_tool_call": first,
            "consecutive_reads": call - first + 1,
            "definitions": outline,
            "message": "The source range matches the first read. Use a definition's lines to read further.",
        }
        compact = json.dumps(result)
        return compact if len(compact) < len(raw) else raw

    @wraps(read_file)
    def read(ctx, filepath, *args, **kwargs):
        tool_lock = getattr(ctx, "tool_lock", None)
        with tool_lock if tool_lock is not None else nullcontext():
            return outline_response(ctx, filepath, read_file(ctx, filepath, *args, **kwargs))

    return read
