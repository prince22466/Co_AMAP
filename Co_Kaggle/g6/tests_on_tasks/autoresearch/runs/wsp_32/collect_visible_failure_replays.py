"""Archive exact development inputs and audit post-pytest choices."""

import argparse
import gzip
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from build_observed_replays import as_object, observed_replays, role_and_arguments
from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from event_funnel_analyzer import DIRECT_PYTEST_RE, pytest_failure_evidence


FAIL_ROLE = "true_imm_real_test_fail"
ASSERTION = re.compile(r"\bAssertionError\b|^\s*[E>]\s+assert\b", re.MULTILINE)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def load_cohort(manifest, task_index):
    digest = hashlib.sha256(task_index.read_bytes()).hexdigest()
    if digest != manifest["task_index_sha256"]:
        raise ValueError("Task index differs from the pinned development manifest")
    tasks = read_jsonl(task_index)
    indexed = {task["instance_id"]: task for task in tasks}
    snapshots = {i: (row["repo"], row["base_commit"]) for i, row in indexed.items()}
    protected = {snapshots[tasks[i]["instance_id"]] for i in QUICK_30_IDX}
    protected.update(snapshots[i] for i in HOLDOUT_IDS)
    cohort = {row["instance_id"]: (row["repo"], row["base_commit"]) for row in manifest["tasks"]}
    if (len(cohort) != len(manifest["tasks"]) or len(set(cohort.values())) != len(cohort)
            or protected.intersection(cohort.values()) or any(snapshots[i] != snap for i, snap in cohort.items())):
        raise ValueError("Development cohort overlaps a protected or duplicate snapshot")
    return [indexed[i] for i in cohort]


def failed_test_choices(examples, requests):
    requests_by_sha = {hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(): row for row in requests}
    failures = []
    for row in examples:
        if row["true_role"] != FAIL_ROLE:
            continue
        messages = requests_by_sha[row["prompt_sha"]]["messages"]
        last_tool = messages[-1]
        identifier = last_tool["tool_call_id"]
        call = next(call["function"] for message in reversed(messages[:-1])
                    for call in message.get("tool_calls") or [] if call["id"] == identifier)
        command = (as_object(call.get("arguments")).get("command") or "").strip()
        if not DIRECT_PYTEST_RE.match(command) or re.search(r"[;&|\r\n]", command):
            continue
        result = as_object(last_tool["content"])
        details = as_object(result.get("details")) or result
        stdout, stderr = details.get("stdout") or "", details.get("stderr") or ""
        failures.append({
            "issue": row["issue"], "prompt_sha": row["prompt_sha"], "pytest_command": command,
            "exit_code": details.get("exit_code"), "evidence": pytest_failure_evidence(stdout, stderr),
            "assertion_visible": bool(ASSERTION.search(f"{stdout}\n{stderr}")), "next_action": row["action"],
        })
    return failures


def observer_choices(path, issue_ids):
    """Join a completed tool response to a tool call in the next single model request."""
    matches = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) < 3 or parts[-3] != "observer" or parts[-2] not in issue_ids or parts[-1] != "events.jsonl":
                continue
            issue = parts[-2]
            pending = None
            for line in archive.read(name).splitlines():
                event = json.loads(line)
                if event["kind"] == "model_start":
                    if pending is not None:
                        if pending["agent"] != event.get("agent_run_id") or pending["started"]:
                            pending = None
                        else:
                            pending["started"] = True
                elif event["kind"] == "agent_event" and not event.get("partial"):
                    calls, responses = event.get("calls") or [], event.get("responses") or []
                    if (pending and pending["started"] and pending["agent"] == event.get("agent_run_id")
                            and len(calls) == 1 and not responses):
                        matches[pending["id"]] = (issue, pending["result"], calls[0])
                    pending = None
                    if len(responses) == 1 and responses[0].get("function_name") == "run_command":
                        response = responses[0]
                        pending = dict(id=response["tool_call_id"], result=as_object(response["response"]),
                                       agent=event.get("agent_run_id"), started=False)
    return matches


def recover_terminal_test_replays(examples, requests, serving, archive, issue_ids):
    """Recover failed-test calls whose next serving request is missing or interleaved."""
    by_tool = observer_choices(archive, issue_ids)
    by_digest = {row["prompt_sha"]: row for row in examples}
    token_index = {row["request_sha"]: row["tokens"] for row in serving}
    candidates = {}
    duplicate_tools = set()
    for request in requests:
        last = request["messages"][-1]
        if last.get("role") != "tool" or last.get("tool_call_id") not in by_tool:
            continue
        identifier = last["tool_call_id"]
        role, _ = role_and_arguments(request["messages"])
        if role != FAIL_ROLE:
            continue
        issue, result, call = by_tool[identifier]
        if as_object(last.get("content")) != result:
            continue
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        action = call["function_name"]
        if digest in by_digest:
            if by_digest[digest]["action"] != action or by_digest[digest]["issue"] != issue:
                raise ValueError(f"Observer and serving request disagree for {digest}")
            continue
        previous = candidates.get(identifier)
        if previous and previous["prompt_sha"] != digest:
            duplicate_tools.add(identifier)
        candidates[identifier] = dict(issue=issue, true_role=role, filepath=None, tokens=token_index[digest],
                                      prompt_sha=digest, action=action, arguments=as_object(call.get("arguments")),
                                      outcome_status=None, outcome_error_type=None, action_source="observer_tool_response")
    return [row for i, row in candidates.items() if i not in duplicate_tools]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--task-index", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.cohort.read_bytes())
    cohort = load_cohort(manifest, args.task_index)
    requests = read_jsonl(args.run / "requests.jsonl")
    serving = read_jsonl(args.run / "replay_tokens.jsonl")
    examples = observed_replays(requests, serving, cohort)
    recovered = recover_terminal_test_replays(examples, requests, serving, args.run / "diagnostics.zip",
                                             {row["instance_id"] for row in cohort})
    examples.extend(recovered)
    failures = failed_test_choices(examples, requests)
    metadata = json.loads((args.run / "neon_metrics.json").read_bytes())
    if metadata.get("adapter_sha256") != manifest["adapter_sha256"]:
        raise ValueError("Development evaluation used unexpected champion weights")
    packed = gzip.compress(json.dumps(examples, separators=(",", ":")).encode(), mtime=0)
    (args.run / "failure_discovery_replays.json.gz").write_bytes(packed)
    summary = {
        "cohort": manifest, "replay_sha256": hashlib.sha256(packed).hexdigest(),
        "calls_joined": len(examples), "roles": dict(Counter(row["true_role"] for row in examples)),
        "observer_recovered_failed_test_calls": len(recovered),
        "visible_assertion_then_submit_issues": sorted({row["issue"] for row in failures
             if row["exit_code"] == 1 and row["assertion_visible"] and row["next_action"] == "submit_patch"}),
        "failed_test_choices": failures,
    }
    (args.run / "failure_discovery_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"calls_joined": len(examples), "failed_test_choices": len(failures),
                      "visible_assertion_then_submit_issues": summary["visible_assertion_then_submit_issues"]}), flush=True)


if __name__ == "__main__":
    main()
