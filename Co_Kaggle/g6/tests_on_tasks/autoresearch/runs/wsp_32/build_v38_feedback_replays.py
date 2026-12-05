"""Build pre-submit replay pairs using executed checks on the exact archived edits."""

import argparse
import gzip
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from audit_replay_failure_evidence import SEED, TOKENIZER_SHA, ToolResponseDecoder
from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX


HERE = Path(__file__).resolve().parent
SEED_SHA = "89b4e0a18432ba839cc718a8e1bd9335554388339425469b0eaae04dfd638e02"
TEMPLATE_SHA = "33204f1acb5bd0002713e16a593847f24ceeafe711ed88bda2a352dc996a3373"
RESPONSE_PREFIX = 'response:edit_file{value:<|"|>'
RESPONSE_SUFFIX = '<|"|>}'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return data


def load_inputs(report, task_index):
    tasks = [json.loads(line) for line in read_pinned(task_index, report["task_index_sha256"]).splitlines() if line]
    by_id = {t["instance_id"]: (t["repo"], t["base_commit"]) for t in tasks}
    protected = {by_id[tasks[i]["instance_id"]] for i in QUICK_30_IDX} | {by_id[i] for i in HOLDOUT_IDS}
    rows = {}
    for source in report["source_replays"]:
        data = read_pinned(HERE / source["path"], source["sha256"])
        for row in json.loads(gzip.decompress(data)):
            if by_id[row["issue"]] in protected:
                raise ValueError("Reserved snapshot in development source")
            rows[row["prompt_sha"]] = row
    return rows, by_id, protected


def observed_diff(row, decoder, case):
    tokens = row["tokens"]
    start = max(i for i, token in enumerate(tokens) if token == decoder.start)
    end = tokens.index(decoder.stop, start + 1)
    response = decoder.decode(tokens[start + 1:end])
    if not response.startswith(RESPONSE_PREFIX) or not response.endswith(RESPONSE_SUFFIX):
        raise ValueError("Expected the recorded source edit response")
    output = json.loads(response[len(RESPONSE_PREFIX):-len(RESPONSE_SUFFIX)])
    delta = output["diff"].encode()
    if (output["status"] != "ok" or output["is_truncated"] or output["filepath"] != case["changed_file"]
            or digest(delta) != case["observed_diff_sha256"]):
        raise ValueError("Archived change differs from the audited source edit")
    return delta


@contextmanager
def original_edit_checkout(case, delta, snapshots, archive_sha=None):
    """Materialize an audited source edit in an isolated temporary snapshot."""
    original = snapshots / f'wsp32-v37-{case["issue"]}'
    with tempfile.TemporaryDirectory(prefix="v38-feedback-") as directory:
        work = Path(directory)
        archive_sha = archive_sha or case.get("source_archive_sha256")
        if archive_sha:
            archive = original / "source.zip"
            read_pinned(archive, archive_sha)
            with zipfile.ZipFile(archive) as z:
                z.extractall(work)
            repo, = work.iterdir()
            if not repo.name.endswith(case["base_commit"]):
                raise ValueError("Unexpected archive snapshot")
            if "base_source_sha256" in case:
                read_pinned(repo / case["changed_file"], case["base_source_sha256"])
        else:
            repo = work / "snapshot"
            source = repo / case["changed_file"]
            source.parent.mkdir(parents=True)
            source.write_bytes(read_pinned(original / "utils.py", case["base_source_sha256"]))
        patch = work / "observed.patch"
        patch.write_bytes(delta if delta.endswith(b"\n") else delta + b"\n")
        subprocess.run(["git", "apply", str(patch)], cwd=repo, check=True)
        expected = next(x["source_sha256"] for x in case["checks"] if x["state"] == "observed_edit")
        read_pinned(repo / case["changed_file"], expected)
        yield repo


def execute_probe(case, probe, delta, snapshots):
    """Run only the fixed CPU probes, with no execution of generated commands."""
    with original_edit_checkout(case, delta, snapshots) as repo:
        libraries = [str(repo)]
        if probe["probe"] == "small_behavior_check" and case["repo"] == "Textualize/rich":
            argv = ["-c", case["focused_probe"]]
            libraries.append(str(snapshots / "wsp32-v36-pytest-diagnostics/packages"))
        elif probe["probe"] in ("compile_changed_source", "compile_with_syntax_warnings_as_errors"):
            argv = ["-m", "py_compile", case["changed_file"]]
            if probe["probe"] == "compile_with_syntax_warnings_as_errors":
                argv[:0] = ["-W", "error::SyntaxWarning"]
        else:
            raise ValueError("Unsupported CPU verification probe")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(libraries), PYTHONIOENCODING="utf-8",
                   PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, *argv], cwd=repo, env=env, capture_output=True,
                                encoding="utf-8", errors="replace", timeout=45)
        if result.returncode != 1 or not result.stderr.strip():
            raise ValueError(f'The probe did not expose the audited defect on {case["issue"]}')
        stderr = result.stderr.replace(str(repo), "[snapshot]").replace("\r\n", "\n")[:5000]
        stdout = result.stdout.replace(str(repo), "[snapshot]").replace("\r\n", "\n")[:5000]
        if any(marker not in stderr for marker in {
            "compile_changed_source": ("SyntaxError",),
            "compile_with_syntax_warnings_as_errors": ("assertion is always true",),
            "small_behavior_check": ("AssertionError", "Span("),
        }[probe["probe"]]):
            raise ValueError(f'The executed check produced a different failure on {case["issue"]}')
        return shlex.join(["python", *argv]), stdout, stderr


def render_tool_extension(template, name, arguments, response):
    prior = {"role": "assistant", "content": "v38-template-anchor"}
    call = {"role": "assistant", "tool_calls": [
        {"id": "v38-check", "function": {"name": name, "arguments": arguments}}
    ]}
    feedback = {"role": "tool", "tool_call_id": "v38-check", "content": json.dumps(response)}
    settings = {"tools": [], "bos_token": "", "add_generation_prompt": False}
    prefix = template.render(messages=[prior], **settings)
    whole = template.render(messages=[prior, call, feedback], **settings)
    if not whole.startswith(prefix):
        raise ValueError("Template tool continuation rewrites the prefix")
    extension = whole[len(prefix):]
    if not extension.startswith(f"<|tool_call>call:{name}{{") or not extension.endswith("<tool_response|>"):
        raise ValueError("Unexpected command and response framing")
    return extension


def rendered_extension(template, command, stdout, stderr):
    response = {
        "status": "error", "error_type": "CommandError",
        "error_message": (stdout + "\n" + stderr).strip() or "Command returned exit status 1",
        "details": {"exit_code": 1, "stdout": stdout, "stderr": stderr},
    }
    return render_tool_extension(template, "run_command", {"command": command}, response)


def select_controls(observed, snapshots, protected, targets):
    seed = json.loads(read_pinned(SEED, SEED_SHA))
    groups = ([(x, "control_submit") for x in seed if x.get("source_run") == "exec_disjoint_pass"
               and (x["true_role"], x.get("action")) == ("true_imm_test_pass", "submit_patch")],
              [(x, "control_edit") for x in observed.values() if x.get("outcome_status") == "ok"
               and x.get("action") == "edit_file"])
    used = set(targets) | protected
    controls = []
    for group in groups:
        count = 0
        for row, label in sorted(group, key=lambda pair: pair[0]["prompt_sha"]):
            snap = snapshots.get(row["issue"])
            if not snap or snap in used:
                continue
            controls.append({"issue": row["issue"], "arm": label, "tokens": row["tokens"],
                             "prompt_sha": row["prompt_sha"], "expected_action": row["action"]})
            used.add(snap)
            count += 1
            if count == 3:
                break
        if count != 3:
            raise ValueError("Insufficient disjoint controls")
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-index", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True, help="Directory containing the verified V37 snapshots")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from jinja2 import Environment
    from tokenizers import Tokenizer

    audit_path = HERE / "v37_pre_submit_cpu_checks.json"
    audit = json.loads(audit_path.read_bytes())
    observed, snapshots, protected = load_inputs(audit, args.task_index)
    decoder = ToolResponseDecoder(args.tokenizer)
    encoder = Tokenizer.from_file(str(args.tokenizer))
    template = Environment().from_string(read_pinned(args.chat_template, TEMPLATE_SHA).decode())
    cases = {c["issue"]: c for c in audit["cases"]}
    rows, checks, target_snapshots = [], [], set()
    for item in audit["verified_defect_replays"]:
        issue = item["issue"]
        case = cases[issue]
        row = observed[item["prompt_sha256"]]
        if (row["issue"], row["true_role"], row["action"]) != (issue, "true_imm_edit_ok", "submit_patch"):
            raise ValueError("Expected an archived submission immediately after a source edit")
        if snapshots[issue] in target_snapshots or snapshots[issue] != (case["repo"], case["base_commit"]):
            raise ValueError("Incorrect or overlapping target snapshot")
        target_snapshots.add(snapshots[issue])
        command, stdout, stderr = execute_probe(case, item, observed_diff(row, decoder, case), args.snapshots)
        checks.append({"issue": issue, "probe": item["probe"], "command": command,
                       "stdout": stdout, "stderr": stderr, "exit_code": 1})
        base = {"issue": issue, "prompt_sha": row["prompt_sha"], "source": case["changed_file"],
                "expected_action": "submit_patch"}
        rows.append(dict(base, arm="recorded", tokens=row["tokens"]))
        for arm, feedback in (("diagnostic", (stdout, stderr)), ("exit_only", ("", ""))):
            extension = rendered_extension(template, command, *feedback)
            ids = encoder.encode(extension, add_special_tokens=False).ids
            if encoder.decode(ids, skip_special_tokens=False) != extension:
                raise ValueError("Tool continuation does not round-trip")
            rows.append(dict(base, arm=arm, tokens=row["tokens"] + ids))

    rows.extend(select_controls(observed, snapshots, protected, target_snapshots))
    result = {"audit_sha256": digest(audit_path.read_bytes()), "tokenizer_sha256": TOKENIZER_SHA,
              "chat_template_sha256": TEMPLATE_SHA, "checks": checks, "rows": rows}
    compressed = gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0)
    args.output.write_bytes(compressed)
    print(json.dumps({"rows": len(rows), "executed_checks": len(checks), "sha256": digest(compressed)}), flush=True)


if __name__ == "__main__":
    main()
