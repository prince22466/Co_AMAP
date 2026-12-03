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
import ast, json, math, re, sys
from pathlib import Path

package, symbols, words = json.loads(sys.argv[1])
workspace = Path.cwd()
roots = [workspace / "src" / package, workspace / package]
root = next((path for path in roots if path.is_dir() and path.resolve().is_relative_to(workspace)), None)
if root is None:
    print("[]")
    raise SystemExit

def stem(word):
    for suffix, min_len in (("ing", 4), ("ed", 4), ("es", 4), ("s", 4)):
        if word.endswith(suffix) and len(word) - len(suffix) >= min_len:
            return word[:-len(suffix)]
    return word

def split_ident(text):
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text).lower().split("_")
    tokens = set()
    for p in parts:
        if len(p) >= 2:
            tokens.add(p)
            tokens.add(stem(p))
    return tokens

def is_overload(node):
    return any(
        (isinstance(d, ast.Name) and d.id == "overload")
        or (isinstance(d, ast.Attribute) and d.attr == "overload")
        for d in getattr(node, "decorator_list", ())
    )

definitions, norm_definitions, filename_matches = {}, {}, []
modules = {}
records = []

def add_def(key, item):
    definitions.setdefault(key, []).append(item)
    norm = ".".join(part.lstrip("_") or part for part in key.split("."))
    if norm != key:
        norm_definitions.setdefault(norm, []).append(item)

def make_item(name, node, qualified):
    item = {"path": name, "line": node.lineno, "symbol": qualified}
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and getattr(node, "end_lineno", None):
        item["end_line"] = node.end_lineno
        body = node.body[1:] if ast.get_docstring(node) is not None else node.body
        if body and body[0].lineno - node.lineno >= 28:
            item["body_line"] = body[0].lineno
    return item

def extract_body_signals(node):
    literals = {}
    attrs = {}
    calls = {}
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            val = child.value.strip()
            if 3 <= len(val) <= 45 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", val):
                literals.setdefault(val, child.lineno)
        elif isinstance(child, ast.Attribute) and not child.attr.startswith("__"):
            attrs.setdefault(child.attr, child.lineno)
        elif isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
            calls.setdefault(child.func.attr, child.lineno)
    return literals, attrs, calls

for path in sorted(root.rglob("*.py"))[:700]:
    if not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > 250_000:
        continue
    name = path.relative_to(workspace).as_posix()
    modules.setdefault(path.stem.casefold(), []).append({"path": name, "line": 1})
    path_tokens = split_ident(path.stem)
    file_hint = {"path": name, "line": 1} if path_tokens & set(words) else None
    if file_hint is not None:
        filename_matches.append(file_hint)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        continue

    def register_func(qualified, short_name, fn_node, path_toks):
        item = make_item(name, fn_node, qualified)
        add_def(qualified, item)
        if qualified != short_name:
            add_def(short_name, item)
        params = [a.arg for a in (fn_node.args.posonlyargs + fn_node.args.args + fn_node.args.kwonlyargs)
                  if a.arg not in {"self", "cls"}]
        param_toks = set()
        for p in params:
            param_toks.update(split_ident(p))
        doc = ast.get_docstring(fn_node) or ""
        doc_first = doc.splitlines()[0] if doc else ""
        doc_toks = set()
        for w in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", doc_first):
            doc_toks.update(split_ident(w))
        lits, attrs, calls = extract_body_signals(fn_node)
        body_toks = set()
        for k in (*lits.keys(), *attrs.keys()):
            body_toks.update(split_ident(k))
        records.append({
            "item": item,
            "is_class": False,
            "name_tokens": split_ident(qualified.replace(".", "_")),
            "param_tokens": param_toks,
            "raw_params": set(params),
            "literals": lits,
            "attrs": attrs,
            "calls": calls,
            "body_tokens": body_toks,
            "doc_tokens": doc_toks,
            "path_tokens": path_toks,
        })
        for child in fn_node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sub_q = qualified + "." + child.name
                sub_item = make_item(name, child, sub_q)
                add_def(sub_q, sub_item)
                add_def(child.name, sub_item)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not is_overload(node):
                register_func(node.name, node.name, node, path_tokens)
        elif isinstance(node, ast.ClassDef):
            cls_item = make_item(name, node, node.name)
            if file_hint is not None and node.name.lower() == path.stem.replace("_", "").lower():
                file_hint.update(line=node.lineno, symbol=node.name)
            add_def(node.name, cls_item)
            doc = ast.get_docstring(node) or ""
            doc_toks = set()
            for w in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", doc.splitlines()[0] if doc else ""):
                doc_toks.update(split_ident(w))
            records.append({
                "item": cls_item,
                "is_class": True,
                "name_tokens": split_ident(node.name),
                "param_tokens": set(),
                "raw_params": set(),
                "literals": {},
                "attrs": {},
                "body_tokens": set(),
                "doc_tokens": doc_toks,
                "path_tokens": path_tokens,
            })
            methods_by_name = {}
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods_by_name.setdefault(child.name, []).append(child)
            for mname, mnodes in methods_by_name.items():
                real = [m for m in mnodes if not is_overload(m)]
                chosen = real if real else mnodes[-1:]
                for child in chosen:
                    register_func(node.name + "." + mname, mname, child, path_tokens)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name) and (tgt.id.startswith("re_") or tgt.id.isupper() or tgt.id.startswith("_is_")):
                    item = {"path": name, "line": node.lineno, "symbol": tgt.id, "end_line": getattr(node, "end_lineno", node.lineno)}
                    add_def(tgt.id, item)
                    records.append({
                        "item": item, "is_class": False, "name_tokens": split_ident(tgt.id),
                        "param_tokens": set(), "raw_params": set(), "literals": {}, "attrs": {},
                        "body_tokens": set(), "doc_tokens": set(), "path_tokens": path_tokens,
                    })

matches = []
seen_keys = set()
def push_match(item, focus_line=None):
    key = (item["path"], item["line"])
    if key in seen_keys:
        return
    seen_keys.add(key)
    entry = dict(item)
    if focus_line is not None and item.get("end_line") and item["line"] <= focus_line <= item["end_line"]:
        entry["focus_line"] = focus_line
    matches.append(entry)

ambiguous = []
for symbol in symbols:
    norm_sym = ".".join(part.lstrip("_") or part for part in symbol.split("."))
    found = definitions.get(symbol) or norm_definitions.get(norm_sym) or ()
    if len(found) == 1:
        push_match(found[0])
    elif found:
        ambiguous.append(found)

# Tier 1b: rare literal / attribute / parameter matches for explicit symbols
for symbol in symbols:
    if len(matches) >= 4:
        break
    if symbol in definitions:
        continue
    lit_hits = []
    for rec in records:
        if rec["is_class"]:
            continue
        if symbol in rec["literals"]:
            lit_hits.append((rec["item"], rec["literals"][symbol]))
        elif symbol in rec["attrs"]:
            lit_hits.append((rec["item"], rec["attrs"][symbol]))
        elif symbol in rec["raw_params"]:
            lit_hits.append((rec["item"], rec["item"]["line"]))
    if 1 <= len(lit_hits) <= 4:
        for item, fline in lit_hits:
            push_match(item, fline)

# An external qualified API named in the issue can identify its rare local use.
for symbol in symbols:
    if len(matches) >= 3:
        break
    owner, dot, member = symbol.rpartition(".")
    if not dot or not owner.rsplit(".", 1)[-1][:1].isupper() or symbol in definitions:
        continue
    call_sites = [(rec["item"], rec["calls"][member]) for rec in records if member in rec.get("calls", ())]
    if not call_sites:
        call_sites = [(rec["item"], rec["attrs"][member]) for rec in records if member in rec["attrs"]]
    if len(call_sites) == 1:
        push_match(*call_sites[0])

# Keep an explicitly named, unique module visible even if it has no matching definition.
for symbol in symbols:
    if len(matches) >= 3:
        break
    if symbol in definitions:
        continue
    filename = symbol.removesuffix(".py").casefold()
    locations = modules.get(filename, ())
    if len(locations) == 1 and not any(item["path"] == locations[0]["path"] for item in matches):
        push_match(locations[0])

for locations in ambiguous:
    if len(matches) >= 3:
        break
    push_match(locations[0])

# Tier 2: IDF-weighted AST BM25 fallback
if len(matches) < 3 and words:
    q_tokens = set()
    for w in words:
        q_tokens.update(split_ident(w))
    N = max(len(records), 1)
    df = {}
    for rec in records:
        all_t = rec["name_tokens"] | rec["param_tokens"] | rec["body_tokens"] | rec["doc_tokens"] | rec["path_tokens"]
        for t in q_tokens & all_t:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((N + 1.0) / (count + 1.0)) + 0.5 for t, count in df.items()}
    scored = []
    for rec in records:
        name_hits = q_tokens & rec["name_tokens"]
        param_hits = q_tokens & rec["param_tokens"]
        body_hits = q_tokens & rec["body_tokens"]
        doc_hits = q_tokens & (rec["doc_tokens"] | rec["path_tokens"])
        distinct = name_hits | param_hits | body_hits | doc_hits
        rare_name = any(df.get(t, 999) <= 4 for t in (name_hits | param_hits))
        if len(distinct) < 2 and not rare_name:
            continue
        score = (
            3.5 * sum(idf.get(t, 0.0) for t in name_hits)
            + 2.5 * sum(idf.get(t, 0.0) for t in param_hits)
            + 1.5 * sum(idf.get(t, 0.0) for t in body_hits)
            + 1.0 * sum(idf.get(t, 0.0) for t in doc_hits)
        )
        if not rec["is_class"]:
            score += 0.3
        if score > 0:
            scored.append((score, -rec["item"]["line"], rec["item"]))
    scored.sort(key=lambda row: (-row[0], row[1]))
    for _, _, item in scored[:5]:
        if len(matches) >= 4:
            break
        push_match(item)

if not matches:
    for left, right in zip(words, words[1:]):
        for location in (definitions.get(left + "_" + right) or norm_definitions.get(left + "_" + right) or ())[:3]:
            push_match(location)
print(json.dumps((matches or filename_matches[:2])[:5]))
"""


def _stem_word(word):
    for suffix, min_len in (("ing", 4), ("ed", 4), ("es", 4), ("s", 4)):
        if word.endswith(suffix) and len(word) - len(suffix) >= min_len:
            return word[:-len(suffix)]
    return word


_STOP_WORDS = frozenset({
    "fixes", "fixing", "fixed", "preserve", "preserving", "issue", "when", "from", "with",
    "this", "that", "have", "been", "what", "which", "where", "into", "more", "some",
    "there", "their", "would", "could", "should", "about", "after", "before", "does",
    "also", "only", "other", "changes", "checklist", "description", "type", "bug",
    "feature", "documentation", "docstrings", "tests", "test", "error", "case", "cases",
    "just", "like", "will", "make", "used", "using", "code", "new", "same", "such",
    "than", "then", "them", "they", "were", "while", "without", "accept", "updated",
    "added", "latest", "default", "args", "appropriate", "pedantic", "review",
})


def issue_references(issue):
    """Prioritize code names written by the reporter and use title + body keywords for AST search."""
    text = re.sub(r"^\s*[-*] \[[ xX]\].*$", "", issue[:3_800], flags=re.MULTILINE)
    text = re.sub(r"^#{1,6}\s+(?:type of changes|checklist)\b.*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r"https?://\S+", "", text)
    reference = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){0,2}"
    explicit = re.findall(rf"`({reference})(?:\(\))?`|\b({reference}\.[A-Za-z_][A-Za-z0-9_]*)\(", text)
    paired = re.findall(r"`([A-Z][A-Za-z0-9]+)`[^.\n]{0,65}\bmethod `([a-z_][A-Za-z0-9_]+)`", text)
    prose_dotted = re.findall(r"\b([A-Za-z][A-Za-z0-9_]*\.[a-z_][A-Za-z0-9_]*)\b", text)
    dunders = re.findall(r"\b(__[a-z][a-z0-9_]*__)\b", text)
    identifiers = re.findall(r"\b([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]+|[A-Z][A-Z0-9_]{2,})\b", text)
    frames = re.findall(r'^\s*File "[^"\r\n]+\.py", line \d+, in ([A-Za-z_]\w*)\s*$',
                        text, flags=re.MULTILINE)
    symbols = [name for name in reversed(frames) if not name.startswith("__")]
    symbols.extend(f"{owner}.{name}" for owner, name in paired)
    symbols.extend(quoted or call for quoted, call in explicit)
    symbols.extend(prose_dotted)
    symbols.extend(dunders)
    symbols.extend(identifiers)

    raw_words = re.findall(r"[a-z][a-z0-9]{2,}", text.lower())
    words = []
    for word in raw_words:
        if word in _STOP_WORDS:
            continue
        words.append(word)
        stemmed = _stem_word(word)
        if stemmed != word and stemmed not in _STOP_WORDS:
            words.append(stemmed)
    return list(dict.fromkeys(symbols))[:20], list(dict.fromkeys(words))[:24]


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


def attach_locations_once(ctx, result, locate, *, attempted, current_path=None, start=None, stop=None):
    if ctx in attempted:
        return False
    locations = locate(ctx)
    attempted.add(ctx)
    hints = [row for row in locations if current_path is None or row["path"] != current_path
             or start is None or stop is None or not start <= row["line"] <= stop]
    if hints:
        result["issue_source_locations"] = hints[:3]
        return True
    return False


def source_hints(read_file, locate=None, *, inline_definitions=False, attempted=None):
    attempted = attempted if attempted is not None else WeakSet()
    previewed_keys = WeakKeyDictionary()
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
        changed = attach_locations_once(ctx, result, locate, attempted=attempted,
                                        current_path=path, start=start, stop=stop)
        remaining = ctx.remaining_time_seconds
        can_read_more = (read_range and isinstance(start, int) and isinstance(stop, int)
                         and (remaining is None or remaining >= 6))
        seen_previews = previewed_keys.setdefault(ctx, set())
        if inline_definitions and can_read_more and len(seen_previews) < 3:
            for location in locations[:4]:
                line, end = location["line"], location.get("end_line", 0)
                body = location.get("body_line", 0)
                focus = location.get("focus_line", 0)
                symbol = location.get("symbol")
                if not symbol or location["path"] != path or (path, symbol) in seen_previews:
                    continue
                short_definition = stop < line <= end < line + 52
                focused_body = focus > stop and line <= focus <= end
                implementation = stop < body <= end
                if not (short_definition or focused_body or implementation):
                    continue
                seen_previews.add((path, symbol))
                if short_definition:
                    preview_start, preview_end = line, end
                elif focused_body:
                    preview_start, preview_end = max(line, focus - 6), min(end, focus + 14)
                else:
                    preview_start, preview_end = body, min(end, body + 17)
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
