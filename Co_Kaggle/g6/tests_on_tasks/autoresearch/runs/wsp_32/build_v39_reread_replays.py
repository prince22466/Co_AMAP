"""Pair diagnostics with and without a real reread of the current source."""

import argparse
import gzip
import json
import sys
import zipfile
from pathlib import Path
from types import ModuleType

from audit_replay_failure_evidence import TOKENIZER_SHA, ToolResponseDecoder
from build_v38_feedback_replays import (
    HERE, TEMPLATE_SHA, digest, load_inputs, observed_diff, original_edit_checkout, read_pinned, render_tool_extension,
)


V38 = HERE / "evals/v38_pre_submit_feedback"
WHEEL_SHA = "e614e1b2fe8d886a634871e4c57f9887e1cc66e8c27300f8503a43c6e3ca82f3"
READ_RANGES = {"fastapi_14479": (520, 570), "fastapi_14794": (365, 485), "rich_3061": (765, 826)}


def load_matcher(wheel):
    """Load the published editing code without unrelated runtime dependencies."""
    read_pinned(wheel, WHEEL_SHA)
    modules = ("adk_eval_core.errors", "adk_eval_core.editing.edit")
    with zipfile.ZipFile(wheel) as archive:
        for name in modules:
            source = name.replace(".", "/") + ".py"
            item = ModuleType(name)
            sys.modules[name] = item
            exec(compile(archive.read(source), source, "exec"), item.__dict__)
    return sys.modules[modules[-1]].apply_replacement


def append_tool(tokens, template, encoder, name, arguments, response):
    serialized = render_tool_extension(template, name, arguments, response)
    extension = encoder.encode(serialized, add_special_tokens=False).ids
    if encoder.decode(extension, skip_special_tokens=False) != serialized:
        raise ValueError("Tool turn does not round-trip through the pinned tokenizer")
    return tokens + extension


def append_failed_edit(tokens, template, encoder, content, action, match):
    arguments = action["arguments"]
    proposal = {key: arguments[key] for key in ("filepath", "old_string", "new_string")}
    attempt = match(content, proposal["old_string"], proposal["new_string"], False)
    if attempt.occurrences or not attempt.error_message or attempt.new_content != content:
        raise ValueError("Expected the actual edit-matching failure from V38")
    response = {"status": "error", "error_type": "FileEditError", "error_message": attempt.error_message}
    return append_tool(tokens, template, encoder, "edit_file", dict(proposal, allow_multiple=False), response)


def build(args):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    edit_checks = json.loads((V38 / "generated_edit_checks.json").read_bytes())
    native = json.loads(read_pinned(V38 / "native_summary.json", edit_checks["native_summary_sha256"]))
    prior = json.loads(gzip.decompress(read_pinned(V38 / "fixtures.json.gz", native["fixture_sha256"])))
    audit = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", prior["audit_sha256"]))
    if native["recorded_actions"][0] != native["recorded_actions"][1]:
        raise ValueError("The source replay is not stable across the two V38 runs")
    actions = {(r["issue"], r["arm"]): r for r in native["recorded_actions"][0]}
    cases = {case["issue"]: case for case in audit["cases"]}
    observed, _, _ = load_inputs(audit, args.task_index)
    decoder = ToolResponseDecoder(args.tokenizer)
    encoder = Tokenizer.from_file(str(args.tokenizer))
    template = Environment().from_string(read_pinned(args.chat_template, TEMPLATE_SHA).decode())
    match = load_matcher(args.edit_wheel)

    rows, windows = [], []
    for row in prior["rows"]:
        issue = row["issue"]
        if row["arm"].startswith("control_"):
            rows.append(row)
        if row["arm"] != "diagnostic":
            continue
        case = cases[issue]
        source = row["source"]
        archive_sha = case.get("source_archive_sha256")
        delta = observed_diff(observed[row["prompt_sha"]], decoder, case)
        with original_edit_checkout(case, delta, args.snapshots, archive_sha) as repo:
            content = (repo / source).read_text(encoding="utf-8")
        prefix = row["tokens"]
        if issue == "fastapi_14479":
            prefix = append_failed_edit(prefix, template, encoder, content, actions[(issue, "diagnostic")], match)
        start, stop = READ_RANGES[issue]
        lines = content.splitlines(keepends=True)
        section = "".join(lines[start - 1:stop])
        if not section.strip() or len(section) > 10000 or stop > len(lines):
            raise ValueError("The source read does not fit within the frozen tool limits")
        call = {"filepath": source, "start_line": start, "end_line": stop}
        response = {"status": "ok", "filepath": source, "content": section, "is_truncated": False}
        prefix_with_read = append_tool(prefix, template, encoder, "read_file", call, response)
        rows.append(dict(row, arm="no_reread", tokens=prefix))
        rows.append(dict(row, arm="current_source", tokens=prefix_with_read))
        windows.append({"issue": issue, "path": source, "start_line": start, "end_line": stop,
                        "sha256": digest(section.encode()), "source_archive_sha256": archive_sha,
                        "includes_failed_edit_result": issue == "fastapi_14479"})
    return {"prior_fixture_sha256": native["fixture_sha256"], "prior_native_sha256": edit_checks["native_summary_sha256"],
            "tokenizer_sha256": TOKENIZER_SHA, "chat_template_sha256": TEMPLATE_SHA, "windows": windows, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--task-index", "--tokenizer", "--chat-template", "--snapshots", "--edit-wheel", "--output"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    fixture = build(args)
    packed = gzip.compress(json.dumps(fixture, separators=(",", ":")).encode(), mtime=0)
    args.output.write_bytes(packed)
    print(json.dumps({"rows": len(fixture["rows"]), "source_windows": len(fixture["windows"]), "sha256": digest(packed)}))


if __name__ == "__main__":
    main()
