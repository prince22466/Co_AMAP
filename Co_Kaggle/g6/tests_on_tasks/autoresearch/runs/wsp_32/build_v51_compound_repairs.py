"""Verify development repairs in which either source change alone leaves a failure."""

import argparse
import gzip
import json
import shlex
import tempfile
import zipfile
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA
from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from build_v38_feedback_replays import TEMPLATE_SHA, digest, read_pinned
from build_v39_reread_replays import append_tool, load_matcher
from build_v43_verified_repairs import git_apply, patch_paths, pytest_result, reference_steps
from remote_v45_repair_rollouts import MODEL_CONTEXT, TOOL_STOP, Episode, seed_snapshot
from run_v50_post_failure_replay import BUNDLE_SHA, FIXTURE_SHA, SOURCE_SHA, checkpoints


REQUESTS_BUNDLE_SHA = "bf8c02634ed730c8662ee7a52ac3a975f0a40e3779a7f4ccc9363ac8f94f7347"
V50_SUMMARY_SHA = "002fa13bb70e6ce23feeb271ee661d720bb018ee7667a35d0c9c5b0ea5b7d99c"
TASK_INDEX_SHA = "e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6"


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Expected one anchored source occurrence")
    return source.replace(old, new, 1)


def restore(repo, files):
    for path, content in files.items():
        (repo / path).write_bytes(content)


def extract(bundle, pin, destination):
    read_pinned(bundle, pin)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(destination)
    return json.loads((destination / "rollouts.json").read_bytes())["cases"]


def markdown_variants(row, repo, observed, matcher):
    if observed["action"] != "edit_file" or observed["response"]["status"] != "ok":
        raise ValueError("Expected the applied native Markdown edit")
    state = Episode(row, repo, repo.parent, None, [], 0, matcher)
    applied = state.handle("edit_file", observed["arguments"])
    if applied != observed["response"]:
        raise ValueError("Could not reproduce the exact native Markdown edit")
    path = applied["filepath"]
    base = (repo / path).read_bytes().decode()
    initializer = '        self.content: TextType = ""'
    typed = '        self.content: Text = Text("", justify=justify)'
    append = "        self.content = self.content + text"
    contextual = ("        if isinstance(text, str):\n"
                  "            text = Text(text)\n"
                  "        text.stylize(context.current_style)\n" + append)
    first = replace_one(base, initializer, typed)
    second = replace_one(base, append, contextual)
    both = replace_one(first, append, contextual)
    return ("initialize_text_buffer", "apply_active_style"), tuple({path: x.encode()} for x in (base, first, second, both))


def padding_variants(repo, task, staged_source):
    padding, syntax = "rich/padding.py", "rich/syntax.py"
    if patch_paths(task["patch"]) != [syntax]:
        raise ValueError("Unexpected published Syntax change")
    base = {path: (repo / path).read_bytes() for path in (padding, syntax)}
    with zipfile.ZipFile(staged_source) as archive:
        member, = [name for name in archive.namelist() if name.endswith("/" + padding)]
        pristine = archive.read(member)
    git_apply(repo, task["patch"].encode())
    corrected = (repo / syntax).read_bytes()
    first = base | {padding: pristine}
    second = base | {syntax: corrected}
    return ("undo_generic_padding_edit", "fix_syntax_padding_style"), (base, first, second, first | {syntax: corrected})


def requests_variants(repo):
    path = "src/requests/utils.py"
    archived = (repo / path).read_bytes().decode()
    typed = '    else:\n        total_length = len(o)\n\n    elif hasattr(o, "len"):'
    syntax = '    elif hasattr(o, "__len__"):\n        total_length = len(o)\n\n    elif hasattr(o, "len"):'
    byte_length = "total_length = len(o.encode('utf-8'))"
    plain_length = "total_length = len(o)"
    base = replace_one(archived, byte_length, plain_length)
    first = replace_one(base, typed, syntax)
    both = replace_one(archived, typed, syntax)
    return ("restore_valid_branching", "measure_encoded_bytes"), tuple({path: x.encode()} for x in (base, first, archived, both))


def check(repo, row, assets):
    result = pytest_result(repo, row["issue"], tuple(shlex.split(row["command"])[1:]), assets)
    if any(digest((repo / path).read_bytes()) != pin for path, pin in row["test_sha256"].items()):
        raise ValueError("A compound repair changed a fixed test")
    return result


def completion(repo, partial, complete, matcher):
    steps = []
    for path, before in partial.items():
        if before == complete[path]:
            continue
        current = before.decode()
        for read_args, read_response, edit_args, edit_response in reference_steps(current, complete[path].decode(), path, matcher):
            outcome = matcher(current, edit_args["old_string"], edit_args["new_string"], False)
            current = outcome.new_content
            steps.extend(({"action": "read_file", "arguments": read_args, "response": read_response},
                          {"action": "edit_file", "arguments": edit_args, "response": edit_response}))
        (repo / path).write_bytes(current.encode())
    if not steps or any((repo / path).read_bytes() != content for path, content in complete.items()):
        raise ValueError("The bounded edits did not reach the complete patch")
    return steps


def append_steps(tokens, template, tokenizer, steps):
    for step in steps:
        tokens = append_tool(tokens, template, tokenizer, step["action"], step["arguments"], step["response"])
    return tokens


def encode_alternative(prefix, template, tokenizer, steps):
    rendered = prefix
    offsets = []
    stop = tokenizer.token_to_id(TOOL_STOP)
    for step in steps:
        start = len(rendered)
        rendered = append_steps(rendered, template, tokenizer, [step])
        end = rendered.index(stop, start) + 1
        offsets.append({"action": step["action"], "start": start - len(prefix), "stop": end - len(prefix)})
    if len(rendered) >= MODEL_CONTEXT:
        raise ValueError("Paired repair replay exceeds the model context")
    return {"tokens": rendered[len(prefix):], "generated_action_spans": offsets}


def measure_case(row, repo, names, states, matcher, assets, template, tokenizer, initial_tokens, observed_state):
    before, first, second, complete = states
    variants = (("neither", before, None), (names[0], first, names[1]), (names[1], second, names[0]),
                ("both", complete, None))
    report, rows = {}, []
    for label, files, pending in variants:
        restore(repo, files)
        result = check(repo, row, assets)
        code = result.get("details", result)["exit_code"]
        if (label == "both" and code != 0) or (label != "both" and code not in {1, 2, 4}):
            raise ValueError(f"Expected only the complete repair to pass {row['issue']}: {label}: {result!r}")
        test_output = result.get("details", result)
        lines = (test_output["stdout"] + "\n" + test_output["stderr"]).splitlines()
        summary = next((line.strip() for line in reversed(lines) if line.strip()), "")
        report[label] = {"exit_code": code, "summary": summary}
        if pending:
            restore(repo, observed_state)
            transitions = completion(repo, observed_state, files, matcher) if observed_state != files else []
            prefix = append_steps(initial_tokens, template, tokenizer, transitions)
            prefix = append_tool(prefix, template, tokenizer, "run_command", {"command": row["command"]}, result)
            turns = completion(repo, files, complete, matcher)
            after = check(repo, row, assets)
            if after.get("exit_code") != 0:
                raise ValueError(f"The remaining correction failed {row['issue']}")
            restore(repo, files)
            undo = completion(repo, files, before, matcher)
            undone = check(repo, row, assets)
            if undone.get("details", undone)["exit_code"] not in {1, 2, 4}:
                raise ValueError(f"Undoing the partial correction unexpectedly passed {row['issue']}")
            target = encode_alternative(prefix, template, tokenizer, turns)
            alternative = encode_alternative(prefix, template, tokenizer, undo)
            report[label]["bounded_completion_passed"] = True
            report[label]["undo_exit_code"] = undone.get("details", undone)["exit_code"]
            rows.append({"issue": row["issue"], "fixed_command": row["command"], "completed_component": label,
                         "remaining_component": pending, "sha256_before": {p: digest(b) for p, b in files.items()},
                         "test_sha256": row["test_sha256"], "failure": result, "tools": turns, "pass": after,
                         "undo_tools": undo, "failed_after_undo": undone, "partial_edit_tools": transitions,
                         "post_failure_tokens": prefix, "completion_continuation": target,
                         "undo_continuation": alternative})
    return report, rows


def build(args):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    tasks = list(map(json.loads, read_pinned(args.task_index, TASK_INDEX_SHA).splitlines()))
    indexed = {r["instance_id"]: r for r in tasks}
    snapshot = lambda t: (t["repo"], t["base_commit"])
    reserved = {snapshot(tasks[i]) for i in QUICK_30_IDX} | {snapshot(indexed[k]) for k in HOLDOUT_IDS}
    fixture = json.loads(gzip.decompress(read_pinned(args.v50_fixture, FIXTURE_SHA)))
    previous = json.loads(read_pinned(args.v49_archive, SOURCE_SHA))
    native = json.loads(read_pinned(args.v50_archive, V50_SUMMARY_SHA))
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    matcher = load_matcher(args.edit_wheel)
    with tempfile.TemporaryDirectory(prefix="v51-compound-") as directory:
        home = Path(directory)
        rich_staged, requests_staged = home / "rich_staged", home / "requests_staged"
        rich_rows = extract(args.rich_bundle, BUNDLE_SHA, rich_staged)
        requests_rows = extract(args.requests_bundle, REQUESTS_BUNDLE_SHA, requests_staged)
        template = Environment().from_string(read_pinned(rich_staged / "chat_template.jinja", TEMPLATE_SHA).decode())
        read_pinned(requests_staged / "chat_template.jinja", TEMPLATE_SHA)
        markdown_home = home / "markdown"
        markdown_home.mkdir()
        md_row, md_repo = checkpoints(rich_staged, markdown_home, fixture, previous, matcher)["rich_3130"]
        pad_row = next(r for r in rich_rows if r["issue"] == "rich_3296")
        req_row = next(r for r in requests_rows if r["issue"] == "requests_6589")
        padding_home, requests_home = home / "padding", home / "requests"
        padding_home.mkdir()
        requests_home.mkdir()
        pad_repo = seed_snapshot(rich_staged, pad_row, padding_home)
        req_repo = seed_snapshot(requests_staged, req_row, requests_home)
        native_edit = next(r for r in native["results"] if r["issue"] == "rich_3130" and r["arm"] == "relevant_read")["events"][0]
        md_context = next(r["tokens"] for r in fixture["rows"] if r["issue"] == "rich_3130" and r["arm"] == "relevant_read")
        md_tokens = append_steps(md_context, template, tokenizer, [native_edit])
        cases = ((md_row, md_repo, md_tokens, 0, *markdown_variants(md_row, md_repo, native_edit, matcher)),
                 (pad_row, pad_repo, pad_row["tokens"], 0, *padding_variants(
                     pad_repo, indexed["rich_3296"], rich_staged / "snapshots/rich_3296.zip")),
                 (req_row, req_repo, req_row["tokens"], 2, *requests_variants(req_repo)))
        summary, rows = {}, []
        selected = set()
        for row, repo, tokens, anchor, names, states in cases:
            issue = row["issue"]
            source_snapshot = snapshot(indexed[issue])
            if source_snapshot in reserved or source_snapshot in selected or row["base_commit"] != source_snapshot[1]:
                raise ValueError("Expected a distinct, non-reserved development snapshot")
            selected.add(source_snapshot)
            checked, completions = measure_case(row, repo, names, states, matcher, args.assets, template, tokenizer,
                                                tokens, states[anchor])
            summary[issue] = {"snapshot": source_snapshot, "fixed_command": row["command"], "variants": checked}
            rows.extend({**item, "snapshot": source_snapshot} for item in completions)
    args.output.mkdir(parents=True, exist_ok=True)
    corpus = {"v50_summary_sha256": V50_SUMMARY_SHA, "task_index_sha256": TASK_INDEX_SHA,
              "tokenizer_sha256": TOKENIZER_SHA, "chat_template_sha256": TEMPLATE_SHA, "rows": rows}
    packed = gzip.compress(json.dumps(corpus, separators=(",", ":")).encode(), mtime=0)
    (args.output / "verified_completions.json.gz").write_bytes(packed)
    report = {"corpus_sha256": digest(packed), "completions": len(rows), "cases": summary}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task-index", "v50-fixture", "v49-archive", "v50-archive", "rich-bundle", "requests-bundle",
                 "edit-wheel", "tokenizer", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--assets", type=Path, default=Path(tempfile.gettempdir()))
    build(parser.parse_args())


if __name__ == "__main__":
    main()
