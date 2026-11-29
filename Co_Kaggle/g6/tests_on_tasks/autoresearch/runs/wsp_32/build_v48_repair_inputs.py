"""Package two held-out Rich repairs from archived model edits and fixed tests."""

import argparse
import gzip
import io
import json
import shlex
import tempfile
import zipfile
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA
from build_observed_replays import observed_replays
from build_v38_feedback_replays import HERE, TEMPLATE_SHA, digest, load_inputs, read_pinned
from build_v39_reread_replays import append_tool, load_matcher
from build_v43_verified_repairs import AUDIT_SHA, git_apply, patch_paths, pytest_result, reference_steps
from build_v45_rollout_inputs import NATIVE_FAILURE, V44_SHA
from event_funnel_analyzer import events_to_tools


STYLE_PROOF_SHA = "91052cafb69a6875082c63337f58377da8cf09c9c397f8000bbb08eb04288756"
DISCOVERY_SHA = "e2792d05a41772a10463c67403b299cbd5b8c1c6e4f72662775c216538984342"
V25_DIAGNOSTICS_SHA = "4e1300fff080767968a279d7c5fd2436d3f3455ae8b7ea42b85022b05e3e0ba2"
NATIVE_FIT_SHA = "0c46ab6c6d93e4c16dc6898e1fce3a6e6206b25f31b791d2242c5cfd4947eac0"
ANCHORS = {
    "rich_3296": "45882f541ede86b78fa1cc5b277098c5b33644d59e538f792cefe7bbac81124c",
    "rich_3130": "31f1da0bbc21cdbbbb419096dffc1a5f7b7acac03e7e29f98f1f51106bca9d06",
}


def json_lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def read_trace(archive, issue, reference):
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        patch, = [n for n in bundle.namelist() if n.endswith(f"/patches/{issue}_returned.patch")]
        log, = [n for n in bundle.namelist() if n.endswith(f"/observer/{issue}/events.jsonl")]
        patch_bytes, raw = bundle.read(patch), bundle.read(log)
    if (digest(patch_bytes), digest(raw)) != (reference["observed_patch_sha256"], reference["archived_events_sha256"]):
        raise ValueError(f"Unexpected development edit provenance for {issue}")
    return patch_bytes, events_to_tools(json_lines(raw))


def verify_seed(task, proof, source, observed, archived_edit, matcher, temp_dir, assets):
    observed_paths = patch_paths(observed.decode())
    protected_paths = patch_paths(task["test_patch"])
    allowed = sorted(set(observed_paths) | set(patch_paths(task["patch"])))
    if set(protected_paths) & set(allowed):
        raise ValueError("Source edits must preserve tests")
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        archive.extractall(temp_dir)
    repo, = temp_dir.iterdir()
    if not repo.name.endswith(task["base_commit"]):
        raise ValueError("Unexpected development checkout")
    args = archived_edit["arguments"]
    filepath, = observed_paths
    if args["filepath"] != filepath or archived_edit["status"] != "ok":
        raise ValueError("Expected one accepted archived source edit")
    original = (repo / filepath).read_bytes().decode()
    changed = matcher(original, args["old_string"], args["new_string"], args.get("allow_multiple") is True)
    git_apply(repo, observed)
    if changed.error_message or changed.new_content.encode() != (repo / filepath).read_bytes():
        raise ValueError("Archived patch differs from execution of the recorded replacement")
    git_apply(repo, task["test_patch"].encode())
    hashes = {p: digest((repo / p).read_bytes()) for p in protected_paths}
    if hashes != proof["test_hashes"]:
        raise ValueError("Fixed test bytes differ from the previous CPU comparison")
    issue = task["instance_id"]
    command = tuple(proof["command"])
    failure = pytest_result(repo, issue, command, assets)
    stdout = failure.get("details", {}).get("stdout", "").replace("\\", "/")
    expected = proof["results"]["observed"]["failed_tests"]
    if failure.get("details", {}).get("exit_code") != 1 or not all(t in stdout for t in expected):
        raise ValueError(f"The seeded regression no longer reproduces for {issue}")
    initial = {p: digest((repo / p).read_bytes()) for p in allowed}

    # Check that bounded edits can finish the repair from this exact starting state.
    seeded = {p: (repo / p).read_bytes() for p in allowed}
    if issue == "rich_3296":
        (repo / filepath).write_bytes(original.encode())
    git_apply(repo, task["patch"].encode())
    repaired = {p: (repo / p).read_bytes() for p in allowed}
    steps = {}
    for path, after in repaired.items():
        (repo / path).write_bytes(seeded[path])
        if after != seeded[path]:
            edits = list(reference_steps(seeded[path].decode(), after.decode(), path, matcher))
            for _, _, edit, _ in edits:
                current = (repo / path).read_bytes().decode()
                change = matcher(current, edit["old_string"], edit["new_string"], False)
                if change.error_message or change.occurrences != 1 or change.strategy != "exact":
                    raise ValueError(f"Could not replay a bounded repair on {path}")
                (repo / path).write_bytes(change.new_content.encode())
            steps[path] = len(edits)
        if (repo / path).read_bytes() != after:
            raise ValueError(f"Exact edits did not reproduce the working repair on {path}")
    success = pytest_result(repo, issue, command, assets)
    if success.get("exit_code") != 0 or " passed" not in success["stdout"]:
        raise ValueError(f"Bounded edits did not pass the original test command for {issue}")
    if any(digest((repo / p).read_bytes()) != pin for p, pin in hashes.items()):
        raise ValueError("A repair changed the fixed tests")
    verification = {"failed_tests_before_edits": expected, "exact_edits_by_file": steps,
                    "passing_pytest_summary": success["stdout"].splitlines()[-1].split(" in ", 1)[0]}
    return hashes, initial, verification


def build(args):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    proof = json.loads(read_pinned(HERE / "evals/v47_localization/rich_development_style_checks.json", STYLE_PROOF_SHA))
    tasks = {r["instance_id"]: r for r in json_lines(read_pinned(args.task_index, proof["task_index_sha256"]))}
    audit = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", AUDIT_SHA))
    indexed, snapshots, reserved = load_inputs(audit, args.task_index)
    prior = json.loads(gzip.decompress(read_pinned(HERE / "evals/v44_verified_repair/fixtures.json.gz", V44_SHA)))
    native = json.loads(gzip.decompress(read_pinned(
        HERE / "evals/v46_corrected_repair/rich3675_verified_trajectories.json.gz", NATIVE_FIT_SHA)))
    fitted = {snapshots[row["issue"]] for row in prior["episodes"] if row["split"] == "fit"}
    fitted.add(tuple(native["development_snapshot"]))
    archived_failure = indexed[NATIVE_FAILURE]
    controls = [*prior["preservation"], {key: archived_failure[key] for key in ("issue", "action", "tokens")}
                | {"role": "archived_failed_test"}]
    selected = {snapshots[i] for i in ANCHORS}
    protected = {snapshots[r["issue"]] for r in controls}
    if len(selected) != 2 or selected & (fitted | reserved | protected) or protected & (fitted | reserved):
        raise ValueError("Development fitting, test and control snapshots must be disjoint")

    discovery = read_pinned(HERE.parent / "wsp_31/discovery02/latest.zip", DISCOVERY_SHA)
    with zipfile.ZipFile(io.BytesIO(discovery)) as archive:
        archive_rows = observed_replays(json_lines(archive.read("requests.jsonl")),
                                        json_lines(archive.read("replay_tokens.jsonl")),
                                        [tasks[issue] for issue in ANCHORS])
        discovery_trace = archive.read("diagnostics.zip")
    prompts = {row["prompt_sha"]: row for row in archive_rows}
    v25 = read_pinned(HERE / "evals/wsp32_v25_firm_probe6/diagnostics.zip", V25_DIAGNOSTICS_SHA)
    chat_template = read_pinned(args.chat_template, TEMPLATE_SHA)
    template = Environment().from_string(chat_template.decode())
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    matcher = load_matcher(args.edit_wheel)

    files, cases, verified = {"chat_template.jinja": chat_template}, [], {}
    for issue, anchor in ANCHORS.items():
        task, evidence = tasks[issue], proof["cases"][issue]
        row = prompts[anchor]
        if row["issue"] != issue or tuple(evidence["snapshot"]) != snapshots[issue]:
            raise ValueError("Observed prefix and pinned checkout identify different tasks")
        patch, trace = read_trace(v25 if issue == "rich_3296" else discovery_trace, issue, evidence)
        first_edit = evidence["first_edit"]
        edit = trace[first_edit - 1]
        if edit["tool_name"] != "edit_file":
            raise ValueError("Expected an archived replacement")
        tokens = row["tokens"]
        if issue == "rich_3296":
            if row["true_role"] != "turn1_init" or [t["tool_name"] for t in trace] != [
                    "read_file", "edit_file", "run_command"]:
                raise ValueError("Expected the observed three-tool padding history")
            for tool in trace:
                tokens = append_tool(tokens, template, tokenizer, tool["tool_name"], tool["arguments"], tool["result"])
        elif row["true_role"] != "true_imm_edit_ok" or row["filepath"] != edit["arguments"]["filepath"]:
            raise ValueError("Expected the exact logged post-edit Markdown prefix")
        source = read_pinned(args.snapshots / f"wsp32-v48-{issue}/source.zip", evidence["source_archive_sha256"])
        with tempfile.TemporaryDirectory(prefix=f"v48-{issue}-") as directory:
            tests, initial, verified[issue] = verify_seed(
                task, evidence, source, patch, edit, matcher, Path(directory), args.snapshots)
        cases.append({"issue": issue, "base_commit": task["base_commit"], "tokens": tokens,
                      "initial_prompt_sha256": anchor, "command": shlex.join(("python", *evidence["command"])),
                      "test_sha256": tests, "initial_source_sha256": initial})
        files[f"snapshots/{issue}.zip"] = source
        files[f"snapshots/{issue}.observed.patch"] = patch
        files[f"snapshots/{issue}.tests.patch"] = task["test_patch"].encode()

    fixtures = {"source_fixture_sha256": STYLE_PROOF_SHA, "cases": cases, "controls": controls}
    files["rollouts.json"] = json.dumps(fixtures, separators=(",", ":")).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w") as bundle:
        for path, content in files.items():
            bundle.writestr(zipfile.ZipInfo(path), content, compress_type=zipfile.ZIP_DEFLATED)
    report = {"bundle_sha256": digest(args.output.read_bytes()), "style_proof_sha256": STYLE_PROOF_SHA,
              "starting_context_tokens": {r["issue"]: len(r["tokens"]) for r in cases},
              "held_out_snapshots": sorted(selected), "fitting_snapshots": sorted(fitted), "cpu_verification": verified}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task-index", "snapshots", "tokenizer", "chat-template", "edit-wheel", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--report", type=Path)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
