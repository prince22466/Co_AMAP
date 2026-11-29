"""Build paired source-visibility probes from observed first-edit histories."""

import argparse
import gzip
import hashlib
import json
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA, ToolResponseDecoder
from build_v38_feedback_replays import HERE, TEMPLATE_SHA, load_inputs, read_pinned
from build_v39_reread_replays import WHEEL_SHA, append_tool, load_matcher
from build_v43_verified_repairs import AUDIT_SHA, FASTAPI_14479_SOURCE_SHA, VALIDATION_ARCHIVES


V46_AUDIT = HERE / "evals/v46_corrected_repair/development_localization_audit.json"
V44_FIXTURE = HERE / "evals/v44_verified_repair/fixtures.json.gz"
V44_SHA = "549f2c95a0cf00823827a3113bf018ab236df2fd44c3726f84e7ab9e2a930b99"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshots_source(directory, case, issue, path):
    snapshot_version = 43 if issue in VALIDATION_ARCHIVES else 37
    archive = directory / f"wsp32-v{snapshot_version}-{issue}" / "source.zip"
    pin = FASTAPI_14479_SOURCE_SHA if issue == "fastapi_14479" else case["source_archive_sha256"]
    read_pinned(archive, pin)
    with zipfile.ZipFile(archive) as source:
        name, = [name for name in source.namelist() if name.endswith("/" + path)]
        if not name.split("/", 1)[0].endswith(case["base_commit"]):
            raise ValueError("Source commit differs from the replay")
        return source.read(name).decode("utf-8")


def windows(case, source_lines):
    targets = case["published_development_change_lines"]
    first, last = max(1, min(targets) - 8), min(len(source_lines), max(targets) + 8)
    width = last - first + 1
    for a, b in case["read_ranges_overlapping_method"]:
        stop = min(b, min(targets) - 1)
        if stop - a + 1 >= width:
            return (first, last), (a, a + width - 1)
    raise ValueError("Could not match the target window to an earlier observed source span")


def returned_reads(tokens, decoder, filepath):
    for index, token in enumerate(tokens):
        if token != decoder.start:
            continue
        stop = tokens.index(decoder.stop, index + 1)
        text = decoder.decode(tokens[index + 1:stop])
        head, tail = 'response:read_file{value:<|"|>', '<|"|>}'
        if text.startswith(head) and text.endswith(tail):
            response = json.loads(text[len(head):-len(tail)])
            if response.get("status") == "ok" and response.get("filepath") == filepath:
                yield response.get("start_line", 1), response["content"].splitlines()


def add_read(tokens, template, encoder, filepath, text_lines, span):
    first, last = span
    content = "\n".join(text_lines[first - 1:last])
    if not content or len(content) > 5000:
        raise ValueError("The source slice does not fit in a single complete tool response")
    query = {"filepath": filepath, "start_line": first, "end_line": last}
    response = dict(query, status="ok", content=content, total_lines=len(text_lines), is_truncated=False)
    return append_tool(tokens, template, encoder, "read_file", query, response)


def assess_first_edit(source, observed, expected, matcher):
    args = observed["arguments"]
    old, new = args.get("old_string"), args.get("new_string")
    if not isinstance(old, str) or not old or not isinstance(new, str):
        raise ValueError("The archived edit has no source replacement pair")
    changed = matcher(source, old, new, args.get("allow_multiple") is True)
    if changed.error_message or changed.new_content == source:
        return {"locally_applied": False, "matched_reference_lines": [], "error": changed.error_message}
    groups = SequenceMatcher(None, source.splitlines(), changed.new_content.splitlines(), autojunk=False).get_opcodes()
    touched = {i + 1 for tag, start, end, _, _ in groups if tag != "equal"
               for i in range(start, max(start + 1, end))}
    return {"locally_applied": True, "strategy": changed.strategy, "touched_source_lines": sorted(touched),
            "matched_reference_lines": sorted(touched.intersection(expected))}


def main():
    from jinja2 import Environment
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("task-index", "tokenizer", "chat-template", "snapshots", "edit-wheel", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    history = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", AUDIT_SHA))
    indexed, snapshots, reserved = load_inputs(history, args.task_index)
    cases = {row["issue"]: row for row in history["cases"]}
    review_bytes = V46_AUDIT.read_bytes()
    review = json.loads(review_bytes)
    prior = json.loads(gzip.decompress(read_pinned(V44_FIXTURE, V44_SHA)))
    cases.update({e["issue"]: e for e in prior["episodes"] if e["issue"] not in cases})
    decoder = ToolResponseDecoder(args.tokenizer)
    encoder = Tokenizer.from_file(str(args.tokenizer))
    template = Environment().from_string(read_pinned(args.chat_template, TEMPLATE_SHA).decode())
    matcher = load_matcher(args.edit_wheel)
    rows, details, observed_edits = [], [], []
    owned_snapshots = set()
    for entry in review["episodes"]:
        issue, prompt, path = (entry[key] for key in ("issue", "prompt_sha256", "path"))
        snap = snapshots[issue]
        if snap in reserved or snap in owned_snapshots:
            raise ValueError("The localization set may only use unique development snapshots")
        owned_snapshots.add(snap)
        observed = indexed[prompt]
        if observed["issue"] != issue or observed["arguments"]["filepath"] != path or observed["action"] != "edit_file":
            raise ValueError("Expected the original first edit")
        row = {"issue": issue, "filepath": path, "original_prompt_sha256": prompt, "tokens": observed["tokens"]}
        expected = entry["published_development_change_lines"]
        source = snapshots_source(args.snapshots, cases[issue], issue, path)
        assessment = assess_first_edit(source, observed, expected, matcher)
        observed_edits.append({"issue": issue, "original_prompt_sha256": prompt, "archived_outcome": observed["outcome_status"],
                               "visible_reference_lines": entry["visible_change_lines"], **assessment})
        if entry["visible_change_lines"] == expected:
            rows.append(dict(row, arm="already_visible"))
            continue
        lines = source.splitlines()
        target, earlier = windows(entry, lines)
        first, last = earlier
        if not any(begin <= first and last < begin + len(text) and
                   text[first - begin:last - begin + 1] == lines[first - 1:last]
                   for begin, text in returned_reads(row["tokens"], decoder, path)):
            raise ValueError(f"The matched source window was not returned verbatim in {issue}")
        rows.append(dict(row, arm="original"))
        for arm, span in (("relevant_read", target), ("earlier_read", earlier)):
            tokens = add_read(row["tokens"], template, encoder, path, lines, span)
            rows.append(dict(row, arm=arm, tokens=tokens))
        details.append({"issue": issue, "path": path, "reference_changed_lines": expected,
                        "original_visible_changed_lines": entry["visible_change_lines"],
                        "relevant_read": list(target), "earlier_read": list(earlier),
                        "snapshot": [snap[0], snap[1]]})

    if len(details) != 3:
        raise ValueError("Expected three incomplete source histories")
    for control in prior["preservation"]:
        snap = snapshots[control["issue"]]
        if snap in reserved or snap in owned_snapshots:
            raise ValueError("The preservation snapshots must be independent")
        owned_snapshots.add(snap)
        rows.append(dict(control, arm="preservation"))
    data = {"source_review_sha256": digest(review_bytes), "v44_fixture_sha256": V44_SHA,
            "task_index_sha256": history["task_index_sha256"],
            "tokenizer_sha256": TOKENIZER_SHA, "chat_template_sha256": TEMPLATE_SHA,
            "details": details, "rows": rows}
    packed = gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(packed)
    summary = {"fixture_sha256": digest(packed), "edit_matcher_sha256": WHEEL_SHA,
               "paired_histories": details, "observed_first_edits": observed_edits}
    (args.output.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sha256": digest(packed), "rows": len(rows), "details": details}))


if __name__ == "__main__":
    main()
