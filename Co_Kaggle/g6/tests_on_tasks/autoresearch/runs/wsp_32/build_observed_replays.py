"""Join serving token captures to the champion's observed next tool calls."""

import argparse
import gzip
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from build_v21_disjoint_corpus import DISCOVERY_19, HOLDOUT_IDS, QUICK_30_IDX, TEST_CMD
from run_evaluator_v2 import DISCOVERY02, DISCOVERY03


def as_object(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def content_text(content):
    if isinstance(content, list):
        return " ".join(part["text"] for part in content if part.get("type") == "text")
    return content if isinstance(content, str) else ""


def role_and_arguments(messages):
    calls = {}
    responses = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = call["function"]
        if message["role"] == "tool" and message.get("tool_call_id") in calls:
            responses.append((message, calls[message["tool_call_id"]], as_object(message.get("content"))))
    if not responses:
        return ("turn1_init" if messages and messages[-1]["role"] == "user" else "unclassified"), {}
    if any(call["name"] == "submit_patch" for _, call, _ in responses):
        return "after_submit_ignore", {}
    message, call, response = responses[-1]
    if message is not messages[-1]:
        return "unclassified", {}

    name, args = call["name"], as_object(call.get("arguments"))
    if name in {"edit_file", "write_file"}:
        if response.get("status") == "ok":
            return "true_imm_edit_ok", args
        if response.get("error_type") == "FileEditError":
            return "true_imm_edit_err", args
    elif name == "read_file" and response.get("status") == "ok":
        return ("true_imm_read_trunc" if response.get("is_truncated") else "true_imm_read_full"), args
    elif name == "run_command":
        has_edit = any(
            earlier["name"] in {"edit_file", "write_file"} and result.get("status") == "ok"
            for _, earlier, result in responses[:-1]
        )
        if not has_edit or not TEST_CMD.search(args.get("command") or ""):
            return "true_imm_cmd_explore", args
        if response.get("error_type") == "CommandTimeoutError":
            return "true_imm_test_timeout", args
        details = as_object(response.get("details")) or response
        status = details.get("exit_code")
        output = f"{details.get('stdout') or ''}\n{details.get('stderr') or ''}".lower()
        if status in {4, 5} or "no tests ran" in output or "collected 0 items" in output:
            return "true_imm_bad_test_path", args
        if status == 0:
            return "true_imm_test_pass", args
        if status in {1, 2}:
            return "true_imm_real_test_fail", args
    return "unclassified", args


def observed_replays(requests, serving_tokens, tasks):
    statements = {row["instance_id"]: " ".join(row["problem_statement"].split()) for row in tasks}
    anchors = {row["instance_id"]: {" ".join(line.split()) for line in row["problem_statement"].splitlines()
                                  if len(line.strip()) >= 40} for row in tasks}
    anchors = {key: {line for line in lines if all(key == other or line not in text
                                                  for other, text in statements.items())}
               for key, lines in anchors.items()}
    tokens = {row["request_sha"]: row["tokens"] for row in serving_tokens}
    result = {}
    conflicting = set()
    previous_messages, previous_issue = [], None
    for current, following in zip(requests, requests[1:]):
        messages = current["messages"]
        user_text = " ".join(" ".join(content_text(row.get("content"))
                                      for row in messages if row["role"] == "user").split())
        matched = {key for key, statement in statements.items() if statement in user_text}
        if not matched:
            matched = {key for key, lines in anchors.items() if any(line in user_text for line in lines)}
        issue = next(iter(matched)) if len(matched) == 1 else None
        if not matched and previous_issue and messages[:len(previous_messages)] == previous_messages:
            issue = previous_issue
        previous_messages, previous_issue = messages, issue

        after = following["messages"]
        extension = after[len(messages):]
        if not issue or not extension or after[:len(messages)] != messages or extension[0]["role"] != "assistant":
            continue
        calls = extension[0].get("tool_calls") or []
        if len(calls) != 1:
            continue
        role, prior_args = role_and_arguments(messages)
        if role in {"unclassified", "after_submit_ignore"}:
            continue
        sha = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
        if sha not in tokens:
            raise ValueError(f"Serving capture missing for request {sha}")
        action = calls[0]["function"]
        response = next((as_object(message.get("content")) for message in extension[1:]
                         if message["role"] == "tool" and message.get("tool_call_id") == calls[0]["id"]), {})
        example = {"issue": issue, "true_role": role, "filepath": prior_args.get("filepath"),
                   "tokens": tokens[sha], "prompt_sha": sha, "action": action["name"],
                   "arguments": as_object(action.get("arguments")), "outcome_status": response.get("status"),
                   "outcome_error_type": response.get("error_type")}
        if sha in result and result[sha] != example:
            conflicting.add(sha)
        result[sha] = example
    return [row for sha, row in result.items() if sha not in conflicting]


def expand_archive(rows, archive_path, tasks):
    by_id = {row["instance_id"]: row for row in tasks}
    snapshot = lambda row: (row["repo"], row["base_commit"])
    reserved = {snapshot(tasks[i]) for i in QUICK_30_IDX} | {snapshot(by_id[i]) for i in HOLDOUT_IDS}
    expanded = rows.copy()
    discovery04 = DISCOVERY_19 - set(DISCOVERY02) - set(DISCOVERY03)
    with zipfile.ZipFile(archive_path) as archive:
        for run, ids in (("discovery03", DISCOVERY03), ("discovery04", sorted(discovery04))):
            requests, serving = (
                [json.loads(line) for line in archive.read(f"experiments/{run}/{name}").splitlines() if line]
                for name in ("requests.jsonl", "replay_tokens.jsonl")
            )
            expanded.extend(observed_replays(requests, serving, [by_id[i] for i in ids]))
    by_sha = {}
    for row in expanded:
        if snapshot(by_id[row["issue"]]) in reserved:
            raise ValueError("Expanded replay corpus contains a reserved snapshot")
        key = row["prompt_sha"]
        if key in by_sha and by_sha[key] != row:
            raise ValueError(f"Conflicting observed labels for request {key}")
        by_sha[key] = row
    return list(by_sha.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--task-index", type=Path, required=True)
    parser.add_argument("--include-archive", type=Path, help="Also build a compressed local corpus from archived discovery03/04.")
    args = parser.parse_args()

    def read_jsonl(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    if hashlib.sha256(args.task_index.read_bytes()).hexdigest() != cohort["task_index_sha256"]:
        raise ValueError("Observed replay task index does not match the cohort")
    ids = {row["instance_id"] for row in cohort["tasks"]}
    all_tasks = read_jsonl(args.task_index)
    tasks = [row for row in all_tasks if row["instance_id"] in ids]
    rows = observed_replays(read_jsonl(args.run / "requests.jsonl"),
                           read_jsonl(args.run / "replay_tokens.jsonl"), tasks)
    if not rows:
        raise ValueError("No observed tool-call pairs were found")
    covered = {row["issue"] for row in rows}
    output = args.run / "observed_replays.json"
    output.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(ids), "covered_tasks": len(covered), "tasks_without_observations": sorted(ids - covered),
                      "labeled_calls": len(rows),
                      "roles": Counter(row["true_role"] for row in rows)}, indent=2))
    if args.include_archive:
        expanded = expand_archive(rows, args.include_archive, all_tasks)
        packed = gzip.compress(json.dumps(expanded, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), mtime=0)
        (args.run / "expanded_observed_replays.json.gz").write_bytes(packed)
        print(json.dumps({"expanded_tasks": len({r["issue"] for r in expanded}),
                          "expanded_calls": len(expanded), "sha256": hashlib.sha256(packed).hexdigest()}))


if __name__ == "__main__":
    main()
