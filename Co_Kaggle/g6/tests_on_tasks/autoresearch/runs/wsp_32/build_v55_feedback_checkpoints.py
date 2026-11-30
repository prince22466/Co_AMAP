"""Verify observed edit attempts and capture independent post-failure inputs."""

import argparse
import gzip
import json
import re
import shlex
import tempfile
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA, ToolResponseDecoder
from build_v38_feedback_replays import HERE, TEMPLATE_SHA, digest, load_inputs, observed_diff, original_edit_checkout, read_pinned
from build_v39_reread_replays import append_tool, load_matcher
from build_v43_verified_repairs import AUDIT_SHA, git_apply, patch_paths, pytest_result
from build_v47_localization_replays import add_read
from remote_v45_repair_rollouts import MODEL_CONTEXT, Episode, parse_call


REQUESTS = "requests_7433"
RICH = "rich_3061"
Q47_FIXTURE = "5d46fa38bc63d3031f708c3be86f8014c2c937a792cf896a6510338bfefba981"
Q47_NATIVE = "7992cfaa8c76744e6e791e0029131a87e0550f1e55730234c0b5ddabb47bbbb5"
Q47_CHECKS = "6a97a3f3b200824843f537f1a8b90b9dbbf2162e46e5123f1c0a5cc2e24d25ac"
Q38_NATIVE = "b413b5149a48e1118aa17a53e0fdbdde170e97de56d253d86b41349ea127b52f"
PYTEST = ("-m", "pytest", "-q", "-x", "-o", "addopts=")


def check_requests(repo, assets, args, tests):
    actual = pytest_result(repo, REQUESTS, args, assets)
    if any(digest((repo / file).read_bytes()) != sha for file, sha in tests.items()):
        raise ValueError("An edit changed the pinned Requests tests")
    details = actual.get("details", actual)
    return actual, details["exit_code"]


def reproducible_failure(result):
    status = result["details"]
    # The traceback and exception matter for the repair. Remove process-specific values.
    output = re.sub(r" at 0x[0-9a-fA-F]+", "", status["stdout"])
    output = re.sub(r" in \d+(?:\.\d+)?s(?=\s*$)", "", output)
    output = output.replace("src\\requests\\", "src/requests/").replace("tests\\test_requests.py", "tests/test_requests.py")
    return {**result, "error_message": output.strip().splitlines()[-1], "details": {**status, "stdout": output}}


def requests_checkpoint(assets, tasks, snapshots, reserved, matcher, template, encoder):
    archive = HERE / "evals/v47_localization"
    fixtures = json.loads(gzip.decompress(read_pinned(archive / "fixtures.json.gz", Q47_FIXTURE)))
    native = json.loads(read_pinned(archive / "native_results.json", Q47_NATIVE))
    verification = json.loads(read_pinned(archive / "native_behavior_checks.json", Q47_CHECKS))
    target, = [row for row in fixtures["details"] if row["issue"] == REQUESTS]
    check, = [row for row in verification["calibration"] if row["issue"] == REQUESTS]
    prompts = {row["arm"]: row["tokens"] for row in fixtures["rows"] if row["issue"] == REQUESTS}
    task = tasks[REQUESTS]
    if (snapshots[REQUESTS] in reserved or tuple(target["snapshot"]) != snapshots[REQUESTS]
            or native["fixture_sha256"] != Q47_FIXTURE or verification["fixture_sha256"] != Q47_FIXTURE):
        raise ValueError("Expected the pinned, disjoint Requests replay")
    actions = {row["arm"]: parse_call(row["text"]) for row in native["results"] if row["issue"] == REQUESTS}
    broken, positive = (actions[arm] for arm in ("earlier_read", "relevant_read"))
    path = target["path"]
    if any(action != "edit_file" or args.get("filepath") != path for action, args in (broken, positive)):
        raise ValueError("Expected two observed edits to the same Requests method")

    source_archive = assets / f"wsp32-v37-{REQUESTS}/source.zip"
    read_pinned(source_archive, check["source_archive_sha256"])
    with tempfile.TemporaryDirectory(prefix="v55-feedback-") as folder:
        home = Path(folder)
        with zipfile.ZipFile(source_archive) as bundle:
            bundle.extractall(home)
        repo, = home.iterdir()
        if not repo.name.endswith(task["base_commit"]):
            raise ValueError("Unexpected source commit")
        git_apply(repo, task["test_patch"].encode())
        tests = {file: digest((repo / file).read_bytes()) for file in patch_paths(task["test_patch"])}
        if tests != check["test_sha256"] or path in tests:
            raise ValueError("Test files differ from the verified development suite")
        source = repo / path
        before = source.read_bytes()
        row = {"test_sha256": tests, "initial_source_sha256": {path: digest(before)}}
        episode = Episode(row, repo, home, None, [], 0, matcher)
        first, last = target["relevant_read"]
        lines = before.decode().splitlines()
        original = prompts["original"]
        if add_read(original, template, encoder, path, lines, (first, last)) != prompts["relevant_read"]:
            raise ValueError("The current source does not reproduce the observed source-visibility input")
        rejected = episode.handle(*broken)
        if rejected.get("error_type") != "FileEditError" or source.read_bytes() != before:
            raise ValueError("Expected the same stale edit to leave the source unchanged")
        args = (*PYTEST, *check["pytest_args"])
        command = shlex.join(("python", *args))
        failed, failed_exit = check_requests(repo, assets, args, tests)
        if failed_exit != 1 or "'AttrProxy' object is not iterable" not in failed["details"]["stdout"]:
            raise ValueError("Expected the same visible Requests regression")
        post_stale_edit = append_tool(original, template, encoder, *broken, rejected)
        tokens = append_tool(post_stale_edit, template, encoder, "run_command", {"command": command},
                             reproducible_failure(failed))
        post_read = add_read(tokens, template, encoder, path, lines, (first, last))
        if len(post_read) >= MODEL_CONTEXT:
            raise ValueError("Expected room for the full native repair")
        applied = episode.handle(*positive)
        if applied["status"] != "ok" or applied["strategy"] != "exact":
            raise ValueError("The observed corrective edit must apply exactly in the matched source")
        repaired = source.read_bytes()
        _, pass_exit = check_requests(repo, assets, args, tests)
        if pass_exit != 0:
            raise ValueError("The unchanged Requests regression must pass after the observed repair")
        old, new = (text.decode().splitlines(keepends=True) for text in (before, repaired))
        change, = [op for op in SequenceMatcher(None, old, new, autojunk=False).get_opcodes() if op[0] != "equal"]
        _, i, j, a, b = change
        stale_replacement = broken[1]["new_string"].strip()
        if stale_replacement != "".join(new[a:b]).strip():
            raise ValueError("The stale proposal must contain the same replacement code")
        narrow = dict(broken[1], old_string="".join(old[i:j]), new_string="".join(new[a:b]))
        source.write_bytes(before)
        retargeted = episode.handle("edit_file", narrow)
        _, retargeted_exit = check_requests(repo, assets, args, tests)
        if retargeted["status"] != "ok" or source.read_bytes() != repaired or retargeted_exit != 0:
            raise ValueError("Retargeting the stale proposal must reproduce the same passing source")

    context = {"issue": REQUESTS, "snapshot": target["snapshot"], "test_sha256": tests, "fixed_command": command,
               "source_sha256": digest(before), "post_stale_edit_tokens": post_stale_edit,
               "post_failed_test_tokens": tokens, "post_current_source_tokens": post_read,
               "passing_edit": positive[1], "non_applicable_edit": broken[1]}
    observations = {"issue": REQUESTS, "snapshot": target["snapshot"], "test_sha256": tests, "fixed_command": command,
                    "source_archive_sha256": check["source_archive_sha256"], "source_before_sha256": digest(before),
                    "passing_source_sha256": digest(repaired), "failure_exit": failed_exit,
                    "archived_stale_edit_applied": False, "cause": rejected["error_type"], "passing_edit_exit": pass_exit,
                    "same_replacement_with_exact_old_string_exit": retargeted_exit,
                    "selected_read_range": [first, last], "prefix_tokens": [len(tokens), len(post_read)]}
    return context, observations


def rich_routing(assets, audit, observed, matcher, decoder):
    native = json.loads(read_pinned(HERE / "evals/v38_pre_submit_feedback/native_summary.json", Q38_NATIVE))
    case, = [row for row in audit["cases"] if row["issue"] == RICH]
    actions = [next(row for row in repeat if row["issue"] == RICH and row["arm"] == "diagnostic")
               for repeat in native["recorded_actions"]]
    if len(actions) != 2 or actions[0] != actions[1] or actions[0]["action"] != "submit_patch":
        raise ValueError("Expected the repeated misrouted edit arguments")
    arguments = actions[0]["arguments"]
    old_lines, new_lines = (arguments[name].splitlines() for name in ("old_string", "new_string"))
    change, = [op for op in SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes() if op[0] != "equal"]
    kind, _, _, start, stop = change
    if kind != "replace" or stop - start != 1:
        raise ValueError("Expected the archived proposal to replace one styling line")
    requested_line = new_lines[start]
    archive = observed[case["replay_prompt_sha256"]]
    delta = observed_diff(archive, decoder, case)
    with original_edit_checkout(case, delta, assets) as repo:
        path = repo / case["changed_file"]
        source = path.read_bytes()
        text = source.decode()
        attempt = matcher(text, arguments["old_string"], arguments["new_string"], False)
        check = pytest_result(repo, RICH, ("-c", case["focused_probe"]), assets)
        diagnostic = check["details"]
        if (arguments["old_string"] in text or text.splitlines().count(requested_line) != 1 or not attempt.error_message
                or attempt.new_content != text or diagnostic["exit_code"] != 1 or "AssertionError" not in diagnostic["stderr"]):
            raise ValueError("Expected an existing replacement and the same still-failing style assertion")
    return {"issue": RICH, "actual_tool": actions[0]["action"], "source_sha256": digest(source), "exact_old_string_matches": 0,
            "existing_changed_line_matches": 1, "rerouted_edit_applied": False, "original_style_probe_exit": diagnostic["exit_code"]}


def main():
    from jinja2 import Environment
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("assets", "task-index", "tokenizer", "template", "edit-wheel", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", AUDIT_SHA))
    observed, snapshots, reserved = load_inputs(audit, args.task_index)
    tasks = {row["instance_id"]: row for line in args.task_index.read_bytes().splitlines() if (row := json.loads(line))}
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    encoder = Tokenizer.from_file(str(args.tokenizer))
    decoder = ToolResponseDecoder(args.tokenizer)
    template = Environment().from_string(read_pinned(args.template, TEMPLATE_SHA).decode())
    matcher = load_matcher(args.edit_wheel)
    context, requests = requests_checkpoint(args.assets, tasks, snapshots, reserved, matcher, template, encoder)
    rich = rich_routing(args.assets, audit, observed, matcher, decoder)
    args.output.mkdir(parents=True, exist_ok=True)
    context = {"native_results_sha256": Q47_NATIVE, "tokenizer_sha256": TOKENIZER_SHA, **context}
    packed = gzip.compress(json.dumps(context, separators=(",", ":")).encode(), mtime=0)
    (args.output / "requests_post_failure.json.gz").write_bytes(packed)
    report = {"checkpoint_sha256": digest(packed), "requests_test": requests, "rich_routing": rich}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
