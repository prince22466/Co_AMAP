"""Locate definitions named in the public issue in the current Python package."""

import json
import re
import shlex
from functools import wraps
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
                definitions.setdefault(qualified, []).append(item)
                if qualified != definition.name:
                    definitions.setdefault(definition.name, []).append(item)

matches = []
for symbol in symbols:
    for location in definitions.get(symbol, ())[:3]:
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


def source_hints(read_file, locate=None):
    attempted = WeakSet()
    locate = locate or issue_source_locator()

    @wraps(read_file)
    def read(ctx, filepath, *args, **kwargs):
        raw = read_file(ctx, filepath, *args, **kwargs)
        if ctx in attempted or not filepath.endswith(".py"):
            return raw
        result = json.loads(raw)
        if result.get("status") != "ok":
            return raw
        attempted.add(ctx)
        start, stop = result.get("start_line"), result.get("end_line")
        path = result.get("filepath", filepath).removeprefix("./")
        locations = [row for row in locate(ctx)
                     if row["path"] != path or start is None or stop is None or not start <= row["line"] <= stop]
        if not locations:
            return raw
        result["issue_source_locations"] = locations[:3]
        return json.dumps(result)

    return read
