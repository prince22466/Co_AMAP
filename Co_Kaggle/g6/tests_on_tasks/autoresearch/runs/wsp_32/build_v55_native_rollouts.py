"""Package two disjoint, verified failure checkpoints for the existing native runner."""

import argparse
import gzip
import json
import shlex
import tempfile
import zipfile
from difflib import unified_diff
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA
from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from build_v38_feedback_replays import HERE, TEMPLATE_SHA, digest, read_pinned
from build_v39_reread_replays import load_matcher
from build_v43_verified_repairs import pytest_result
from build_v54_native_crossovers import TASK_SHA
from build_v55_feedback_checkpoints import REQUESTS, Q47_CHECKS
from remote_v45_repair_rollouts import RESPONSE, TOOL_START, matches_seed_failure, parse_call, seed_snapshot, selects_fixed_check
from run_v50_post_failure_replay import BUNDLE_SHA, FIXTURE_SHA, SOURCE_SHA, checkpoints


MARKDOWN = "rich_3130"
ADAPTATION = "rich_3675"


def before_last_check(tokens, tokenizer, command):
    marker = tokenizer.token_to_id(TOOL_START)
    first = max(i for i, token in enumerate(tokens) if token == marker)
    text = tokenizer.decode(tokens[first:], skip_special_tokens=False)
    call, separator, response = text.partition(RESPONSE)
    action, arguments = parse_call(call)
    if (not separator or action != "run_command" or not selects_fixed_check(arguments.get("command"), command)
            or not response.endswith("<tool_response|>")):
        raise ValueError("The existing history must end with the fixed failing test")
    return tokens[:first]


def markdown_case(rich_bundle, matcher, tokenizer):
    fixture = json.loads(gzip.decompress(read_pinned(
        HERE / "evals/v50_post_failure_localization/fixtures.json.gz", FIXTURE_SHA)))
    native = json.loads(read_pinned(HERE / "evals/v49_native_validation/native_summary.json", SOURCE_SHA))
    if fixture["rollout_bundle_sha256"] != BUNDLE_SHA or fixture["tokenizer_sha256"] != TOKENIZER_SHA:
        raise ValueError("Unexpected Markdown checkpoint provenance")
    read_pinned(rich_bundle, BUNDLE_SHA)
    state = fixture["details"][MARKDOWN]
    original, = [row for row in fixture["rows"] if row["issue"] == MARKDOWN and row["arm"] == "original"]
    with tempfile.TemporaryDirectory(prefix="v55-markdown-") as folder:
        home = Path(folder)
        staged = home / "input"
        with zipfile.ZipFile(rich_bundle) as bundled:
            bundled.extractall(staged)
        row, repo = checkpoints(staged, home, fixture, native, matcher)[MARKDOWN]
        source = state["candidate_source_sha256"]
        if source.keys() != row["initial_source_sha256"].keys():
            raise ValueError("Expected the same editable source files")
        files = staged / "snapshots"
        source_archive = (files / f"{MARKDOWN}.zip").read_bytes()
        patch = []
        with zipfile.ZipFile(files / f"{MARKDOWN}.zip") as base:
            for path, expected in source.items():
                name, = [name for name in base.namelist() if name.endswith("/" + path)]
                initial = base.read(name)
                current = read_pinned(repo / path, expected)
                patch.extend(unified_diff(initial.decode().splitlines(keepends=True), current.decode().splitlines(keepends=True),
                                          fromfile=f"a/{path}", tofile=f"b/{path}"))
        tests = (files / f"{MARKDOWN}.tests.patch").read_bytes()
        controls = json.loads((staged / "rollouts.json").read_bytes())["controls"]
        command = state["fixed_command"]
        metadata = {"issue": MARKDOWN, "base_commit": row["base_commit"], "command": command,
                    "initial_source_sha256": source, "test_sha256": row["test_sha256"],
                    "tokens": before_last_check(original["tokens"], tokenizer, command)}
    return metadata, (source_archive, "".join(patch).encode(), tests), controls


def requests_case(directory, assets, task):
    evidence = json.loads((directory / "verification.json").read_bytes())
    pin = evidence["checkpoint_sha256"]
    row = json.loads(gzip.decompress(read_pinned(directory / "requests_post_failure.json.gz", pin)))
    if (row["tokenizer_sha256"] != TOKENIZER_SHA or row["snapshot"] != [task["repo"], task["base_commit"]]
            or row["issue"] != REQUESTS):
        raise ValueError("Unexpected Requests checkpoint provenance")
    checks = json.loads(read_pinned(HERE / "evals/v47_localization/native_behavior_checks.json", Q47_CHECKS))
    check, = [case for case in checks["calibration"] if case["issue"] == REQUESTS]
    source = read_pinned(assets / f"wsp32-v37-{REQUESTS}/source.zip", check["source_archive_sha256"])
    failure = {"exit_code": 1, "diagnostic": "TypeError: 'AttrProxy' object is not iterable"}
    metadata = {"issue": REQUESTS, "base_commit": task["base_commit"], "command": row["fixed_command"],
                "initial_source_sha256": {row["passing_edit"]["filepath"]: row["source_sha256"]},
                "test_sha256": row["test_sha256"], "tokens": row["post_stale_edit_tokens"],
                "expected_seed_failure": failure}
    return metadata, (source, b"", task["test_patch"].encode()), pin


def build(args, tokenizer, matcher):
    ordered = [json.loads(line) for line in read_pinned(args.task_index, TASK_SHA).splitlines()]
    tasks = {task["instance_id"]: task for task in ordered}
    snapshot = lambda task: (task["repo"], task["base_commit"])
    reserved = {snapshot(ordered[i]) for i in QUICK_30_IDX} | {snapshot(tasks[i]) for i in HOLDOUT_IDS}
    markdown, md_files, controls = markdown_case(args.rich_bundle, matcher, tokenizer)
    requests, req_files, pin = requests_case(args.checkpoint, args.assets, tasks[REQUESTS])
    cases = (requests, markdown)
    selected = [snapshot(tasks[row["issue"]]) for row in (*cases, *controls)]
    if len(set(selected)) != len(selected) or set(selected) & (reserved | {snapshot(tasks[ADAPTATION])}):
        raise ValueError("Native cases and preservation controls must be disjoint from fitting and scored snapshots")
    template = read_pinned(args.template, TEMPLATE_SHA)
    fixture = {"source_fixture_sha256": pin, "markdown_fixture_sha256": FIXTURE_SHA, "cases": cases, "controls": controls}
    with tempfile.TemporaryDirectory(prefix="v55-native-preflight-") as folder:
        home = Path(folder)
        archive = home / "native.zip"
        with zipfile.ZipFile(archive, "w") as output:
            payload = {"chat_template.jinja": template, "rollouts.json": json.dumps(fixture, separators=(",", ":")).encode()}
            for row, files in zip(cases, (req_files, md_files), strict=True):
                for suffix, contents in zip((".zip", ".observed.patch", ".tests.patch"), files, strict=True):
                    payload[f'snapshots/{row["issue"]}{suffix}'] = contents
            for name, content in payload.items():
                output.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)
        staged = home / "staged"
        with zipfile.ZipFile(archive) as packaged:
            packaged.extractall(staged)
        preflight = {}
        for row in cases:
            issue = row["issue"]
            checkpoint = home / issue
            checkpoint.mkdir()
            repo = seed_snapshot(staged, row, checkpoint)
            args_ = shlex.split(row["command"])
            outcome = pytest_result(repo, issue, args_[1:], args.assets)
            if not matches_seed_failure(row, outcome):
                raise ValueError(f"The packaged {issue} checkpoint failed to reproduce its diagnostic: {outcome}")
            preflight[issue] = {"failure_exit": outcome["details"]["exit_code"], "preserved_prefix_tokens": len(row["tokens"]),
                                "source": row["initial_source_sha256"], "tests": row["test_sha256"]}
        data = archive.read_bytes()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    return {"bundle_sha256": digest(data), "requests_checkpoint_sha256": pin, "markdown_fixture_sha256": FIXTURE_SHA,
            "adaptation_snapshot": ADAPTATION, "cases": preflight, "control_issues": [row["issue"] for row in controls]}


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rich-bundle", "checkpoint", "assets", "task-index", "edit-wheel", "tokenizer", "template",
                 "output", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    outcome = build(args, Tokenizer.from_file(str(args.tokenizer)), load_matcher(args.edit_wheel))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
