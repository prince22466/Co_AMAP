"""Calibrate the V47 task checks and score native first actions against them."""

import argparse
import gzip
import json
import tempfile
import warnings
import zipfile
from pathlib import Path

from build_v38_feedback_replays import HERE, digest, load_inputs, read_pinned
from build_v39_reread_replays import WHEEL_SHA, load_matcher
from build_v43_verified_repairs import (
    AUDIT_SHA, FASTAPI_14479_SOURCE_SHA, VALIDATION_ARCHIVES, git_apply, patch_paths, pytest_result,
)
from build_v47_localization_replays import V46_AUDIT, assess_first_edit
from remote_v31_dispatch_replays import CHAMPION_SHA, make_engine, verify_adapter
from remote_v45_repair_rollouts import Episode, generate, parse_call


FIXTURE_SHA = "5d46fa38bc63d3031f708c3be86f8014c2c937a792cf896a6510338bfefba981"
CHECKS = {
    "fastapi_14794": ("tests/test_response_dependency.py",),
    "fastapi_14479": ("tests/test_invalid_sequence_param.py",),
    "requests_7433": ("-p", "pytest_httpbin.plugin",
                      "tests/test_requests.py::TestRequests::test_getattr_proxy_stream_follows_redirect"),
    "requests_6589": ("-p", "pytest_httpbin.plugin",
                      "tests/test_requests.py::TestRequests::test_content_length_for_string_data_counts_bytes"),
}


def native_replay(fixture, adapter_dir):
    from vllm.lora.request import LoRARequest

    verify_adapter(adapter_dir, CHAMPION_SHA)
    engine, params = make_engine()
    results = generate(engine, params, engine.get_tokenizer(), LoRARequest("champion", 1, str(adapter_dir)),
                       [row["tokens"] for row in fixture["rows"]])
    return {"fixture_sha256": FIXTURE_SHA, "adapter_sha256": CHAMPION_SHA,
            "results": [{"issue": row["issue"], "arm": row["arm"], "text": text, "finish_reason": reason,
                         "generated_tokens": len(tokens)}
                        for row, (tokens, text, _, _, reason) in zip(fixture["rows"], results, strict=True)]}


def behavior_check(repo, issue, assets):
    arguments = ("-m", "pytest", "-q", "-x", "-o", "addopts=", *CHECKS[issue])
    outcome = pytest_result(repo, issue, arguments, assets)
    run = outcome.get("details", outcome)
    return {"exit_code": run["exit_code"], "stdout_tail": run["stdout"].splitlines()[-4:],
            "stderr_tail": run["stderr"].splitlines()[-4:]}


def syntax_diagnostics(text, filename):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        try:
            compile(text, filename, "exec")
        except SyntaxError as error:
            return {"syntax_error": {"line": error.lineno, "message": error.msg}}
    return {"syntax_error": None,
            "syntax_warnings": [{"line": w.lineno, "message": str(w.message)} for w in caught]}


def paired_outcomes(cases):
    comparisons = []
    for case in cases:
        proposals = {p["arm"]: p for p in case["proposals"]}
        if "relevant_read" not in proposals:
            continue
        arms = {}
        for arm in ("original", "earlier_read", "relevant_read"):
            item = proposals[arm]
            check = item.get("behavior_check")
            arms[arm] = {"action": item["action"], "matches_archived_call": item["matches_archived_call"],
                         "source_edit_applied": item["locally_applied"],
                         "lines_returned_by_read": item.get("reference_lines_returned", []),
                         "changed_reference_lines": item.get("matched_reference_lines", []),
                         "syntax_error": item.get("syntax_error"),
                         "behavior_check_exit": check["exit_code"] if check else None}
        repaired = [arm for arm, item in arms.items() if item["behavior_check_exit"] == 0]
        comparisons.append({"issue": case["issue"], "arms": arms, "passing_arms": repaired,
                            "repaired_only_after_relevant_read": repaired == ["relevant_read"]})
    return comparisons


def assess_actions(fixture, task_index, assets, match, native, run_checks):
    history = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", AUDIT_SHA))
    observed, snapshots, reserved = load_inputs(history, task_index)
    tasks = {t["instance_id"]: t for t in map(json.loads, task_index.read_bytes().splitlines())}
    history_cases = {r["issue"]: r for r in history["cases"]}
    expected = {(r["issue"], r["arm"]) for r in fixture["rows"]}
    calls = {}
    if native is not None:
        if native["fixture_sha256"] != FIXTURE_SHA or native["adapter_sha256"] != CHAMPION_SHA:
            raise ValueError("Native replay must use the pinned fixture and champion")
        calls = {(r["issue"], r["arm"]): parse_call(r["text"]) for r in native["results"]}
        if calls.keys() != expected or len(native["results"]) != len(expected):
            raise ValueError("Incomplete or duplicate native replay rows")

    calibrated, controls = [], []
    review = json.loads(read_pinned(V46_AUDIT, fixture["source_review_sha256"]))
    references = {r["issue"]: r["published_development_change_lines"] for r in review["episodes"]}
    for issue in CHECKS:
        rows = [r for r in fixture["rows"] if r["issue"] == issue]
        original = next(r for r in rows if r["arm"] in {"original", "already_visible"})
        archived = observed[original["original_prompt_sha256"]]
        task, target = tasks[issue], original["filepath"]
        if snapshots[issue] in reserved or archived["issue"] != issue:
            raise ValueError("Expected an archived development issue")
        version = 43 if issue in VALIDATION_ARCHIVES else 37
        pin = (VALIDATION_ARCHIVES.get(issue) or
               (FASTAPI_14479_SOURCE_SHA if issue == "fastapi_14479" else
                history_cases[issue]["source_archive_sha256"]))
        archive = assets / f"wsp32-v{version}-{issue}" / "source.zip"
        read_pinned(archive, pin)
        tests = patch_paths(task["test_patch"])
        source_paths = patch_paths(task["patch"])
        if target not in source_paths or set(source_paths) & set(tests):
            raise ValueError("Expected a source-only reference edit")
        with tempfile.TemporaryDirectory(prefix="v47-localization-") as directory:
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(directory)
            repo, = Path(directory).iterdir()
            if not repo.name.endswith(task["base_commit"]):
                raise ValueError("Wrong development checkout")
            git_apply(repo, task["test_patch"].encode())
            test_hashes = {p: digest((repo / p).read_bytes()) for p in tests}
            source = (repo / target).read_bytes().decode("utf-8")
            episode = Episode({"test_sha256": test_hashes}, repo, Path(directory), None, [], 0, match)
            base = behavior_check(repo, issue, assets) if run_checks else None
            proposals = [("archived", archived["action"], archived["arguments"])]
            if calls:
                proposals.extend((r["arm"], *calls[issue, r["arm"]]) for r in rows)
            scores = []
            for arm, action, arguments in proposals:
                result = {"arm": arm, "action": action, "locally_applied": False}
                if arm != "archived":
                    result["matches_archived_call"] = (action, arguments) == (archived["action"], archived["arguments"])
                if episode.resolve(arguments.get("filepath")) == repo / target and action == "read_file":
                    response = episode.handle(action, arguments)
                    if response["status"] == "ok":
                        start = response["start_line"]
                        lines = response["content"].splitlines()
                        source_lines = source.splitlines()
                        result["reference_lines_returned"] = [
                            i for i in references[issue] if 0 <= i - start < len(lines) and lines[i - start] == source_lines[i - 1]
                        ]
                if episode.resolve(arguments.get("filepath")) == repo / target and action == "edit_file":
                    old, new = arguments.get("old_string"), arguments.get("new_string")
                    if isinstance(old, str) and old and isinstance(new, str):
                        result.update(assess_first_edit(source, {"arguments": arguments}, references[issue], match))
                        if result["locally_applied"]:
                            replacement = match(source, old, new, arguments.get("allow_multiple") is True)
                            result.update(syntax_diagnostics(replacement.new_content, target))
                            if run_checks:
                                (repo / target).write_bytes(replacement.new_content.encode())
                                result["behavior_check"] = behavior_check(repo, issue, assets)
                                (repo / target).write_bytes(source.encode())
                scores.append(result)
            if (archived["outcome_status"] == "ok") != scores[0]["locally_applied"]:
                raise ValueError(f"Archived edit outcome did not reproduce for {issue}")
            git_apply(repo, task["patch"].encode())
            positive = behavior_check(repo, issue, assets) if run_checks else None
            if run_checks and (base["exit_code"] != 1 or positive["exit_code"] != 0):
                raise ValueError(f"Expected base failure and reference pass for {issue}. Base={base!r}, reference={positive!r}")
            if {p: digest((repo / p).read_bytes()) for p in tests} != test_hashes:
                raise ValueError("A source edit changed the development tests")
            calibrated.append({"issue": issue, "source_archive_sha256": pin, "test_sha256": test_hashes,
                               "pytest_args": CHECKS[issue], "base": base, "reference": positive, "proposals": scores})

    if calls:
        for row in fixture["rows"]:
            if row["arm"] == "preservation":
                action, _ = calls[row["issue"], row["arm"]]
                controls.append({"issue": row["issue"], "archived_action": row["action"], "native_action": action})
    return {"fixture_sha256": FIXTURE_SHA, "edit_matcher_sha256": WHEEL_SHA,
            "native_replay": native is not None, "ran_behavior_checks": run_checks,
            "calibration": calibrated, "preservation": controls, "paired_comparisons": paired_outcomes(calibrated)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    commands = parser.add_subparsers(dest="mode", required=True)
    generate_cli = commands.add_parser("generate")
    generate_cli.add_argument("--champion", required=True, type=Path)
    assess = commands.add_parser("assess")
    for name in ("task-index", "snapshots", "edit-wheel"):
        assess.add_argument("--" + name, required=True, type=Path)
    assess.add_argument("--native", type=Path)
    assess.add_argument("--run-checks", action="store_true", help="Run pytest after reviewing generated source edits")
    args = parser.parse_args()
    fixture = json.loads(gzip.decompress(read_pinned(args.fixture, FIXTURE_SHA)))
    if args.mode == "generate":
        report = native_replay(fixture, args.champion)
    else:
        native = json.loads(args.native.read_bytes()) if args.native else None
        report = assess_actions(fixture, args.task_index, args.snapshots, load_matcher(args.edit_wheel), native,
                                args.run_checks)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
