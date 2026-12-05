"""Execute alternative native actions against the same pinned repair checkpoints."""

import argparse
import gzip
import json
import re
import shlex
import tempfile
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from build_v38_feedback_replays import digest, read_pinned
from build_v39_reread_replays import load_matcher
from build_v43_verified_repairs import pytest_result
from remote_v45_repair_rollouts import Episode, seed_snapshot


ISSUE = "rich_3675"
SOURCE = "rich/console.py"
RUN_SHA = "04035b4195c0d10a450b861e5d5c6a393a41996478f97ae376cb0f8808e1019b"
TRACE_SHA = "0c46ab6c6d93e4c16dc6898e1fce3a6e6206b25f31b791d2242c5cfd4947eac0"
BUNDLE_SHA = "bf8c02634ed730c8662ee7a52ac3a975f0a40e3779a7f4ccc9363ac8f94f7347"
TASK_SHA = "e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6"


def check(repo, row, assets):
    if any(digest((repo / path).read_bytes()) != expected for path, expected in row["test_sha256"].items()):
        raise ValueError("The pinned test changed during source replay")
    command = shlex.split(row["command"])
    if command[:3] != ["python", "-m", "pytest"]:
        raise ValueError("Expected the unchanged fixed pytest command")
    result = pytest_result(repo, ISSUE, command[1:], assets)
    details = result.get("details", result)
    output = details["stdout"]
    assertion = next(iter(re.findall(r"^>\s+(assert .+)$", output, re.MULTILINE)), None)
    if details["exit_code"] not in (0, 1) or (details["exit_code"] and assertion is None):
        raise ValueError(f"Expected a passing test or a visible assertion: {output}")
    return {"exit_code": details["exit_code"], "assertion": assertion}


def episode_for(row, repo, matcher):
    return Episode(row, repo, repo.parent, None, [], 0, matcher)


def replay(row, repo, matcher, assets, events, initial):
    target = repo / SOURCE
    target.write_bytes(initial)
    state = episode_for(row, repo, matcher)
    checkpoints = {}
    for step, event in enumerate(events, 1):
        if event["action"] == "edit_file":
            result = state.handle("edit_file", event["arguments"])
            if result != event["response"] or result["status"] != "ok":
                raise ValueError(f"Step {step} could not reproduce its successful native edit")
        if event["fixed_pytest"]:
            actual = check(repo, row, assets)
            result = event["response"].get("details", event["response"])
            if actual["exit_code"] != result["exit_code"] or (
                    actual["assertion"] and actual["assertion"] not in result["stdout"]):
                raise ValueError(f"Step {step} did not reproduce the native test outcome")
            checkpoints[step] = (target.read_bytes(), actual)
    return checkpoints


def trial(row, repo, matcher, assets, start, action, arguments):
    target = repo / SOURCE
    target.write_bytes(start)
    response = episode_for(row, repo, matcher).handle(action, arguments)
    end = target.read_bytes()
    return end, {"action": action, "applied": response["status"] == "ok", "source_changed": end != start,
                 "source_sha256": digest(end), "error_type": response.get("error_type"),
                 "test": check(repo, row, assets)}


def observed_action(trace, events, step):
    turn = trace["turns"][step - 1]
    event = events[step - 1]
    if (turn["step"], turn["action"]) != (step, event["action"]):
        raise ValueError("Observed native turn disagrees with the executed event")
    return {"action": event["action"], "arguments": event["arguments"],
            "action_tokens": turn["action_tokens"], "recorded_step": step}


def single_change(before, after):
    left, right = (source.decode().splitlines(keepends=True) for source in (before, after))
    change, = [op for op in SequenceMatcher(None, left, right, autojunk=False).get_opcodes() if op[0] != "equal"]
    return change, left, right


def isolated_final_addition(before, after, states):
    (kind, start, _, c, end), old_lines, new_lines = single_change(before, after)
    if kind != "insert" or start == len(old_lines):
        raise ValueError("Expected the observed final edit to insert a branch before an unchanged line")
    for stop in range(start + 1, len(old_lines) + 1):
        anchor = "".join(old_lines[start:stop])
        if all(state.count(anchor.encode()) == 1 for state in states):
            return {"filepath": SOURCE, "old_string": anchor, "new_string": "".join(new_lines[c:end]) + anchor}
    raise ValueError("Could not anchor the observed final addition in every checkpoint")


def reverse_condition_change(before, after):
    (kind, start, stop, c, end), old_lines, new_lines = single_change(before, after)
    if kind != "replace":
        raise ValueError("Expected the observed first-value edit to replace just its condition and comment")
    return {"filepath": SOURCE, "old_string": "".join(new_lines[c:end]), "new_string": "".join(old_lines[start:stop])}


def build(args):
    native = json.loads(read_pinned(args.native_summary, RUN_SHA))
    trace = json.loads(gzip.decompress(read_pinned(args.trajectory, TRACE_SHA)))
    tasks = [json.loads(line) for line in read_pinned(args.task_index, TASK_SHA).splitlines()]
    match = load_matcher(args.edit_wheel)
    snapshot = lambda task: [task["repo"], task["base_commit"]]
    task, = [entry for entry in tasks if entry["instance_id"] == ISSUE]
    reserved = [snapshot(tasks[i]) for i in QUICK_30_IDX] + [snapshot(t) for t in tasks if t["instance_id"] in HOLDOUT_IDS]
    if snapshot(task) in reserved or snapshot(task) != trace["development_snapshot"] or trace["summary_sha256"] != RUN_SHA:
        raise ValueError("Expected the exact, disjoint development snapshot")
    read_pinned(args.bundle, BUNDLE_SHA)
    with tempfile.TemporaryDirectory(prefix="wsp54-native-") as home:
        folder = Path(home)
        bundle, workspace = folder / "bundle", folder / "workspace"
        workspace.mkdir()
        with zipfile.ZipFile(args.bundle) as archive:
            archive.extractall(bundle)
        rollout = json.loads((bundle / "rollouts.json").read_bytes())
        row, = [item for item in rollout["cases"] if item["issue"] == ISSUE]
        if row["base_commit"] != task["base_commit"] or row["test_sha256"] != trace["test_sha256"]:
            raise ValueError("Seeded source and tests must match the observed trajectories")
        repo = seed_snapshot(bundle, row, workspace)
        initial = (repo / SOURCE).read_bytes()
        event_sets, verified = {}, {}
        for arm in ("candidate", "random"):
            episode, = [item for item in native["results"][arm]["episodes"] if item["issue"] == ISSUE]
            recorded = trace["trajectories"][arm]
            if episode["outcome"] != recorded["outcome"] or native["adapter_sha256"][arm] != recorded["adapter_sha256"]:
                raise ValueError("Observed trajectory does not match the native run")
            event_sets[arm] = episode["events"]
            verified[arm] = replay(row, repo, match, args.assets, episode["events"], initial)
        former, latter = (event_sets[arm] for arm in ("candidate", "random"))
        failed, successful = (verified[arm] for arm in ("candidate", "random"))
        if failed[5] != successful[5] or [x[1]["exit_code"] for x in (*failed.values(), *successful.values())] != [1, 1, 1, 1, 1, 1, 0]:
            raise ValueError("Expected equal first failure and one verified end state")
        clean, success = successful[11]
        mode_one = observed_action(trace["trajectories"]["random"], latter, 8)
        other_first_edit = observed_action(trace["trajectories"]["candidate"], former, 8)
        mode_zero = observed_action(trace["trajectories"]["random"], latter, 10)
        submit = observed_action(trace["trajectories"]["candidate"], former, 10)
        if any(action["action"] != "edit_file" for action in (mode_one, other_first_edit, mode_zero)) or submit["action"] != "submit_patch":
            raise ValueError("The observed contrast must include two edits and an early submit")
        progress_state, progress_failure = successful[7]
        _, advancing = trial(row, repo, match, args.assets, progress_state, mode_one["action"], mode_one["arguments"])
        _, alternate = trial(row, repo, match, args.assets, progress_state,
                             other_first_edit["action"], other_first_edit["arguments"])
        if not advancing["applied"] or advancing["source_sha256"] != digest(successful[9][0]):
            raise ValueError("The first native corrective edit must reproduce the next source state")
        if advancing["test"] != successful[9][1] or advancing["test"] == progress_failure:
            raise ValueError("The first native corrective edit must expose the next check")
        states = {"common_failure": successful[5], "failed_arm_end": failed[9],
                  "successful_arm_before_final_edit": successful[9]}
        crossovers, isolated = {}, {}
        addition = isolated_final_addition(successful[9][0], clean, [state for state, _ in states.values()])
        for tag, (state, _) in states.items():
            _, crossovers[tag] = trial(row, repo, match, args.assets, state, mode_zero["action"], mode_zero["arguments"])
            _, isolated[tag] = trial(row, repo, match, args.assets, state, "edit_file", addition)
            expected = 0 if tag == "successful_arm_before_final_edit" else 1
            if not isolated[tag]["applied"] or isolated[tag]["test"]["exit_code"] != expected:
                raise ValueError(f"The isolated final addition produced an unexpected result in {tag}")
        reverted = reverse_condition_change(successful[7][0], successful[9][0])
        if clean.decode().count(reverted["old_string"]) != 1:
            raise ValueError("The passing source must contain just one copy of the observed first condition")
        _, reversed_edit = trial(row, repo, match, args.assets, clean, "edit_file", reverted)
        if not reversed_edit["applied"] or reversed_edit["test"] != successful[7][1]:
            raise ValueError("Reverting the first condition should restore its original failure")
        _, submitted = trial(row, repo, match, args.assets, successful[9][0], submit["action"], submit["arguments"])
        positive = crossovers["successful_arm_before_final_edit"]
        if (not positive["applied"] or positive["source_sha256"] != digest(clean) or positive["test"] != success
                or isolated["successful_arm_before_final_edit"]["source_sha256"] != digest(clean)):
            raise ValueError("The final edit must reproduce the known success state")
        if submitted["source_changed"] or submitted["test"]["exit_code"] != 1:
            raise ValueError("Submission must leave the fixed test failing in the matched control")
        prompt = trace["trajectories"]["random"]["turns"][9]
        if prompt["after_fixed_pytest_exit"] != 1 or prompt["action_tokens"] != mode_zero["action_tokens"]:
            raise ValueError("The successful action must follow the actual native failure")
        early = trace["trajectories"]["random"]["turns"][7]
        if early["after_fixed_pytest_exit"] != 1 or early["action_tokens"] != mode_one["action_tokens"]:
            raise ValueError("The first corrective edit must follow the actual native failure")
        progress = {arm: [{"step": step, "source_sha256": digest(source), **outcome}
                          for step, (source, outcome) in checks.items()] for arm, checks in verified.items()}
        report = {"issue": ISSUE, "snapshot": snapshot(task), "native_summary_sha256": RUN_SHA, "trajectory_sha256": TRACE_SHA,
                  "bundle_sha256": BUNDLE_SHA, "test_sha256": row["test_sha256"], "fixed_command": row["command"],
                  "reproduced_checks": progress, "final_edit_crossovers": crossovers,
                  "matched_assertion_progress": {"advancing_edit": advancing, "alternate_edit": alternate},
                  "isolated_final_addition_crossovers": isolated,
                  "revert_first_value_condition_on_passing_source": reversed_edit, "matched_submit_control": submitted,
                  "matched_passing_repair": positive}
        pair = {"issue": ISSUE, "snapshot": snapshot(task), "native_summary_sha256": RUN_SHA, "trajectory_sha256": TRACE_SHA,
                "test_sha256": row["test_sha256"], "fixed_command": row["command"],
                "source_sha256": digest(successful[9][0]), "before": successful[9][1], "tokens": prompt["tokens"],
                "passing_edit": mode_zero, "unchanged_submit": submit}
        if alternate["applied"] and alternate["test"] == progress_failure:
            pair["earlier_assertion"] = {"source_sha256": digest(progress_state), "before": progress_failure,
                                         "tokens": early["tokens"], "advancing_edit": mode_one,
                                         "non_advancing_edit": other_first_edit}
    return report, pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("native-summary", "trajectory", "task-index", "bundle", "edit-wheel", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path(tempfile.gettempdir()))
    args = parser.parse_args()
    report, pair = build(args)
    args.output.mkdir(parents=True, exist_ok=True)
    pair_bytes = gzip.compress(json.dumps(pair, separators=(",", ":")).encode(), mtime=0)
    (args.output / "observed_repair_pair.json.gz").write_bytes(pair_bytes)
    report["pair_sha256"] = digest(pair_bytes)
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
