"""Recover native tool-dispatch continuations for disjoint observed histories."""

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path, PurePosixPath

from build_v21_disjoint_corpus import DATA, HOLDOUT_IDS, QUICK_30_IDX, ROOT, parse_gemma4_call

CORPUS = Path("/content/expanded_observed_replays.json.gz")
CORPUS_SHA = "4c92ee0a0208c8138a87c96ce0aed2e72aae1a0b517b45108a9f8b926a52b941"
CHAMPION_SHA = "8a018d2df7d8bc367925533ce0488ee1bbadeecd7ac813fdd3a97d5b9d3c9815"
ACTIONS = {"read_file", "edit_file", "run_command", "submit_patch"}
ROLES = {
    "true_imm_real_test_fail", "true_imm_bad_test_path", "true_imm_edit_ok",
    "true_imm_test_pass", "true_imm_read_full", "true_imm_read_trunc", "turn1_init",
}
CALL = "<|tool_call>call:"


def read_development_rows():
    tasks = [json.loads(line) for line in (DATA / "tasks.jsonl").read_text().splitlines() if line]
    snapshots = {row["instance_id"]: (row["repo"], row["base_commit"]) for row in tasks}
    protected_ids = HOLDOUT_IDS | {tasks[index]["instance_id"] for index in QUICK_30_IDX}
    protected = {snapshots[issue] for issue in protected_ids}
    corpus = CORPUS.read_bytes()
    if hashlib.sha256(corpus).hexdigest() != CORPUS_SHA:
        raise ValueError("Unexpected development corpus SHA-256")
    rows = json.loads(gzip.decompress(corpus))
    issues = {row["issue"] for row in rows}
    if issues - snapshots.keys() or protected & {snapshots[issue] for issue in issues}:
        raise ValueError("Unknown or reserved snapshot in development corpus")
    return rows, snapshots, protected


def select_replays(rows):
    selected = {}
    for row in rows:
        role, action = row["true_role"], row["action"]
        if role not in ROLES or action not in ACTIONS:
            continue
        key = (row["issue"], role, action)
        selected.setdefault(key, row)
    return list(selected.values())


def make_engine():
    from adk_submission.server import _round_up_vllm_lora_rank
    from vllm import LLM, SamplingParams

    assets = json.loads((ROOT / "assets.json").read_text())
    engine = LLM(
        model=assets["model"], dtype="bfloat16", max_model_len=32768,
        max_num_seqs=8, max_num_batched_tokens=2048, enable_lora=True, max_loras=1,
        max_lora_rank=_round_up_vllm_lora_rank(1), gpu_memory_utilization=0.82,
        scheduler_reserve_full_isl=False, tensor_parallel_size=1,
    )
    tokenizer = engine.get_tokenizer()
    params = SamplingParams(
        temperature=0.0, top_p=0.95, max_tokens=4096,
        stop_token_ids=[tokenizer.convert_tokens_to_ids(token) for token in ("<tool_call|>", "<turn|>")],
        skip_special_tokens=False,
    )
    return engine, params


def native_calls(engine, params, rows, name, slot, adapter):
    from vllm.lora.request import LoRARequest

    outputs = engine.generate(
        [{"prompt_token_ids": row["tokens"]} for row in rows], params,
        lora_request=LoRARequest(name, slot, str(adapter)), use_tqdm=False,
    )
    tokenizer = engine.get_tokenizer()
    for row, output in zip(rows, outputs, strict=True):
        generated = list(output.outputs[0].token_ids)
        action, arguments = parse_gemma4_call(tokenizer.decode(generated, skip_special_tokens=False))
        yield row, action, arguments, generated


def verify_adapter(directory, expected_sha):
    if hashlib.sha256((directory / "adapter_model.safetensors").read_bytes()).hexdigest() != expected_sha:
        raise ValueError(f"Adapter {directory.name} weights differ from the pinned SHA-256")


def replay_observed(destination, champion):
    rows, _, _ = read_development_rows()
    selected = select_replays(rows)
    print(f"Replaying {len(selected)} observed development prompts", flush=True)
    engine, params = make_engine()
    boundary = engine.get_tokenizer().encode(CALL, add_special_tokens=False)
    replayed = []
    agreement = Counter()
    for row, action, arguments, generated in native_calls(engine, params, selected, "champion", 1, champion):
        if action != row["action"]:
            continue
        for index in range(len(generated) - len(boundary) + 1):
            if generated[index:index + len(boundary)] == boundary:
                dispatch = generated[:index + len(boundary)]
                replayed.append({**row, "dispatch_ids": dispatch, "native_arguments": arguments,
                                 "native_output_ids": generated})
                agreement[row["true_role"], action] += 1
                break

    out = destination / "native_dispatch.json.gz"
    pending = out.with_suffix(".tmp")
    pending.write_bytes(gzip.compress(json.dumps(replayed, separators=(",", ":")).encode(), mtime=0))
    pending.replace(out)
    summary = {
        "corpus_sha256": CORPUS_SHA, "adapter_sha256": CHAMPION_SHA,
        "attempted": len(selected), "reproduced": len(replayed),
        "reproduced_actions": {f"{role}/{action}": count for (role, action), count in sorted(agreement.items())},
    }
    (destination / "replays_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def valid_repair(action, arguments):
    filename = arguments.get("filepath")
    if not filename or filename in {".", ".."}:
        return False
    path = PurePosixPath(filename)
    if path.is_absolute() or ".." in path.parts:
        return False
    if action == "read_file":
        return True
    old = arguments.get("old_string")
    new = arguments.get("new_string")
    return action == "edit_file" and bool(old) and new is not None and old != new


def focused_screen_cases(cases, snapshots):
    targets, controls = [], []
    seen = {}
    for row in sorted(cases, key=lambda item: item["prompt_sha"]):
        role, action = row["true_role"], row["action"]
        if (role, action) == ("true_imm_real_test_fail", "submit_patch"):
            targets.append(row)
            continue
        bucket = seen.setdefault((role, action), set())
        snapshot = snapshots[row["issue"]]
        if len(bucket) < 2 and snapshot not in bucket:
            bucket.add(snapshot)
            controls.append(row)
    return targets + controls


def first_divergence_phase(baseline, generated, tool_start, action_changed):
    first = next((i for i, (a, b) in enumerate(zip(baseline, generated)) if a != b),
                 min(len(baseline), len(generated)))
    if tool_start not in baseline or first < baseline.index(tool_start):
        return "before_tool_call"
    return "tool_choice" if action_changed else "tool_arguments"


def screen_candidate(destination, champion, focused=False, repeat_champion=False):
    manifest = json.loads((destination / "measured_repair_manifest.json").read_text())
    if not manifest["compiled"]:
        raise ValueError("No adapter passed measured calibration")
    entries = {item["control"]: item for item in manifest["compiled"]}
    adapters = {"champion": champion}
    if repeat_champion:
        adapters["champion_repeat"] = champion
    for name in ("candidate", "random"):
        entry = entries[name]
        adapters[name] = destination / "adapters" / entry["adapter"]
        verify_adapter(adapters[name], entry["sha256"])

    _, snapshots, protected = read_development_rows()
    native_path = ROOT / "harvest32/v31/native_dispatch.json.gz"
    native = json.loads(gzip.decompress(native_path.read_bytes()))
    seed = json.loads((ROOT / "harvest32/clean_v21/real_replays.json").read_text())
    rows = {row["prompt_sha"]: row for row in native}
    for row in seed:
        if row["issue"] in snapshots and row["true_role"] in ROLES and row["action"] in ACTIONS:
            rows.setdefault(row["prompt_sha"], row)
    cases = list(rows.values())
    if protected & {snapshots[row["issue"]] for row in cases}:
        raise ValueError("Reserved snapshot in native screen")
    if focused:
        cases = focused_screen_cases(cases, snapshots)
    engine, params = make_engine()
    tool_start = engine.get_tokenizer().convert_tokens_to_ids("<|tool_call>")
    baseline = {}
    summary = {}
    for slot, (name, adapter) in enumerate(adapters.items(), 1):
        recovered = set()
        counts = Counter()
        phases = Counter()
        for row, action, arguments, generated in native_calls(engine, params, cases, name, slot, adapter):
            key = row["prompt_sha"]
            if name == "champion":
                baseline[key] = (action, arguments, generated)
            base_action, base_args, base_tokens = baseline[key]
            if base_action is None:
                continue
            role = row["true_role"]
            if role == "true_imm_real_test_fail" and row["action"] == base_action == "submit_patch":
                counts["targets"] += 1
                if valid_repair(action, arguments):
                    recovered.add(snapshots[row["issue"]])
                    counts["valid_repairs"] += 1
            else:
                counts["preservation"] += 1
                action_changed = action != base_action
                edit_changed = (base_action == "edit_file" and valid_repair(base_action, base_args)
                                and (action_changed or arguments != base_args))
                if action_changed:
                    counts["action_regressions"] += 1
                    if role == "true_imm_test_pass" and base_action == "submit_patch":
                        counts["verified_submit_regressions"] += 1
                if edit_changed:
                    counts["edit_regressions"] += 1
                if action_changed or edit_changed:
                    phases[first_divergence_phase(base_tokens, generated, tool_start, action_changed)] += 1
        summary[name] = {**counts, "recovered_snapshots": len(recovered), "control_divergence_phase": dict(phases)}
        print(name, json.dumps(summary[name]), flush=True)
    candidate, random = summary["candidate"], summary["random"]
    summary["passed"] = (
        candidate["recovered_snapshots"] >= 2 and candidate["recovered_snapshots"] > random["recovered_snapshots"]
        and not candidate.get("verified_submit_regressions", 0) and not candidate.get("edit_regressions", 0)
        and candidate.get("action_regressions", 0) <= 1
    )
    path = destination / ("focused_screen_summary.json" if focused else "screen_summary.json")
    path.write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", action="store_true", help="Compare a qualified adapter to both controls.")
    parser.add_argument("--focused", action="store_true", help="Use all targets and a small snapshot-balanced control sample.")
    parser.add_argument("--repeat-champion", action="store_true", help="Measure the unchanged champion's replay variability.")
    parser.add_argument("--version", choices=("v31", "v32", "v33", "v34", "v35"), default="v31")
    args = parser.parse_args()
    if (args.focused or args.repeat_champion) and not args.screen:
        parser.error("--focused and --repeat-champion require --screen")
    if args.version != "v31" and not args.screen:
        parser.error("This version reuses the V31 native replay corpus and requires --screen here")
    destination = ROOT / "harvest32" / args.version
    destination.mkdir(parents=True, exist_ok=True)
    champion = ROOT / "champion/adapters/wsp_r1"
    verify_adapter(champion, CHAMPION_SHA)
    if args.screen:
        screen_candidate(destination, champion, args.focused, args.repeat_champion)
    else:
        replay_observed(destination, champion)


if __name__ == "__main__":
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    main()
