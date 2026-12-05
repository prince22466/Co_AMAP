"""Resume the two V49 repairs with matched source windows after a failing test."""

import argparse
import gzip
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from build_v38_feedback_replays import TEMPLATE_SHA, digest, read_pinned
from build_v39_reread_replays import load_matcher
from remote_v31_dispatch_replays import ROOT, make_engine, verify_adapter
from remote_v45_repair_rollouts import Episode, TOOL_START, fixed_check, run_episodes, seed_snapshot


FIXTURE_SHA = "898a217ecded943eb1709277224212f535a18c6e3d68ef1e8c5916ebeddb56f0"
SOURCE_SHA = "8c669dc37583a8c7f5b38499ddab5d72882abe47db019adc9071b9d4df06592a"
BUNDLE_SHA = "d0c30e4de95b8ec83781a46943590aaea87614a2de718deecfe8ed7a1cf4cf24"
CANDIDATE_SHA = "f6da4b7bde32dd385f2f86f2b1f39d7f10901664be3c5509080b62a56714ee34"


def checkpoints(staged, directory, fixture, recorded, matcher):
    """Reapply the observed source changes through the same local edit implementation."""
    case_data = json.loads((staged / "rollouts.json").read_bytes())
    cases = {}
    for row in case_data["cases"]:
        issue = row["issue"]
        snapshot_home = directory / issue
        snapshot_home.mkdir()
        path = seed_snapshot(staged, row, snapshot_home)
        evidence = fixture["details"][issue]
        observed = next(x for x in recorded["results"]["candidate"]["episodes"] if x["issue"] == issue)
        previous = Episode(row, path, snapshot_home, None, [], 0, matcher)
        events = observed["events"][:evidence["failed_test_step"]]
        last = events[-1]
        if not last["fixed_pytest"] or last["response"].get("details", {}).get("exit_code") != 1:
            raise ValueError("Expected a failed fixed test at the recorded checkpoint")
        for event in events:
            if event["action"] not in {"edit_file", "write_file"} or event["response"]["status"] != "ok":
                continue
            actual = previous.handle(event["action"], event["arguments"])
            response = event["response"]
            if (actual["status"] != "ok" or actual["filepath"] != response["filepath"]
                    or actual["occurrences"] != response["occurrences"]):
                raise ValueError("The archived source edit did not replay")
        if previous.edits != evidence["prior_applied_edits"]:
            raise ValueError("The checkpoint covers different source edits")
        expected = evidence["candidate_source_sha256"] | row["test_sha256"]
        if {p: digest((path / p).read_bytes()) for p in expected} != expected:
            raise ValueError("The source or tests differ from the pinned checkpoint")
        cases[issue] = (row, path)
    if set(cases) != set(fixture["details"]):
        raise ValueError("Reconstructed cases differ from the fixture")
    return cases


def episode_grid(case_rows, fixture, home, deps, tokenizer, matcher):
    ongoing = []
    start = tokenizer.convert_tokens_to_ids(TOOL_START)
    for variant in fixture["rows"]:
        issue, arm = variant["issue"], variant["arm"]
        row, checkpoint = case_rows[issue]
        label = f"{issue}.{arm}"
        working = home / label
        working.mkdir()
        repo = working / "workspace"
        shutil.copytree(checkpoint, repo)
        ids = variant["tokens"]
        instance = dict(row, issue=label)
        ongoing.append(Episode(instance, repo, working, deps, ids, ids.count(start), matcher))
    return ongoing


def run(args):
    fixture = json.loads(gzip.decompress(read_pinned(args.fixture, FIXTURE_SHA)))
    recorded = json.loads(read_pinned(args.archive, SOURCE_SHA))
    if fixture["source_summary_sha256"] != SOURCE_SHA or recorded["adapter_sha256"]["candidate"] != CANDIDATE_SHA:
        raise ValueError("Expected the archived V49 comparison and candidate")
    expected = {(issue, arm) for issue in fixture["details"] for arm in ("original", "earlier_read", "relevant_read")}
    variants = {(row["issue"], row["arm"]) for row in fixture["rows"]}
    if variants != expected or len(fixture["rows"]) != len(expected):
        raise ValueError("Expected one of each matched read per issue")
    read_pinned(args.seed_bundle, BUNDLE_SHA)
    matcher = load_matcher(args.edit_wheel)
    with tempfile.TemporaryDirectory(prefix="v50-replay-") as directory:
        home = Path(directory)
        staged = home / "inputs"
        with zipfile.ZipFile(args.seed_bundle) as zipped:
            zipped.extractall(staged)
        case_rows = checkpoints(staged, home, fixture, recorded, matcher)
        if args.preflight:
            print(json.dumps({"fixture_sha256": FIXTURE_SHA, "candidate_sha256": CANDIDATE_SHA, "variants": len(variants)}))
            return
        from jinja2 import Environment
        from vllm.lora.request import LoRARequest

        for row, path in case_rows.values():
            failure = fixed_check(path, row["command"], args.deps, path.parent)
            if failure.get("details", {}).get("exit_code") != 1:
                raise ValueError("The fixed test did not reproduce the checkpoint failure")
        verify_adapter(args.adapter, CANDIDATE_SHA)
        engine, params = make_engine()
        tokenizer = engine.get_tokenizer()
        template = Environment().from_string(read_pinned(staged / "chat_template.jinja", TEMPLATE_SHA).decode())
        runs = episode_grid(case_rows, fixture, home, args.deps, tokenizer, matcher)
        request = LoRARequest("v49_candidate", 1, str(args.adapter))
        outputs = run_episodes(engine, params, tokenizer, request, template, runs)
    results = []
    for row in outputs:
        issue, arm = row["issue"].split(".")
        results.append({**row, "issue": issue, "arm": arm})
    report = {"fixture_sha256": FIXTURE_SHA, "adapter_sha256": CANDIDATE_SHA, "driver_sha256": digest(Path(__file__).read_bytes()),
              "results": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "archive", "seed-bundle", "edit-wheel"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--deps", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and any(v is None for v in (args.adapter, args.deps, args.output)):
        parser.error("Native replay requires --adapter, --deps, and --output")
    run(args)


if __name__ == "__main__":
    main()
