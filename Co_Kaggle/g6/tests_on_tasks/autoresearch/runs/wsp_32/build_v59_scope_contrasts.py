"""Construct test-command arguments from recorded calls and executed development checks."""

import argparse
import gzip
import json
import shlex
import tarfile
import tempfile
import zipfile
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA, ToolResponseDecoder
from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from build_v38_feedback_replays import (
    HERE, RESPONSE_PREFIX, RESPONSE_SUFFIX, SEED, SEED_SHA, digest, read_pinned,
)
from build_v43_verified_repairs import git_apply, patch_paths, pytest_result
from build_v54_native_crossovers import TASK_SHA
from build_v58_pre_submit import summary
from remote_v45_repair_rollouts import TOOL_START, TOOL_STOP


SCOPE_SHA = "826af6bf231b802bad8a694a3ac9d43447fbaa562e84dcaba8ba8e581db6f743"
SCOPE = HERE / "evals/v59_test_scope/scope_differential.json"
PAD_TEST = "tests/test_syntax.py::test_syntax_padding"
URL_PROBE = """from rich.highlighter import ReprHighlighter
from rich.text import Text

for url in ("https://example.org/a;b", "https://example.org/~folder"):
    text = Text(url)
    ReprHighlighter().highlight(text)
    assert any(span.style == "repr.url" and span.start == 0 and span.end == len(text)
               for span in text.spans), (url, text.spans)
print("Both URLs retain a single full-length URL span")
"""
COMMANDS = {
    "rich_3296": f"pytest {PAD_TEST} -q -o addopts=",
    "rich_3067": shlex.join(("python", "-c", URL_PROBE)),
}


def archived_edit(row, decoder, expected):
    tokens = row["tokens"]
    start = max(i for i, token in enumerate(tokens) if token == decoder.start)
    stop = tokens.index(decoder.stop, start + 1)
    response = decoder.decode(tokens[start + 1:stop])
    if not response.startswith(RESPONSE_PREFIX) or not response.endswith(RESPONSE_SUFFIX):
        raise ValueError("The stored history must end in the real edit response")
    edited = json.loads(response[len(RESPONSE_PREFIX):-len(RESPONSE_SUFFIX)])
    patch = edited["diff"].encode()
    if edited["status"] != "ok" or edited["is_truncated"] or digest(patch) != expected:
        raise ValueError("The source edit differs from the audited patch")
    return patch


def verify_states(issue, task, command, audit, row, decoder, assets):
    archive = (assets / "wsp32-v48-rich_3296/source.zip" if issue == "rich_3296"
               else assets / "wsp32-v57-published-snapshots/rich_3067.tgz")
    read_pinned(archive, audit["snapshot_sha256"])
    patch = archived_edit(row, decoder, audit["observed_diff_sha256"])
    arguments = shlex.split(command)
    executable = ["-m", "pytest", *arguments[1:]] if arguments[0] == "pytest" else arguments[1:]
    with tempfile.TemporaryDirectory(prefix="wsp-v59-command-") as directory:
        work = Path(directory)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(work)
            repo, = work.iterdir()
            if not repo.name.endswith(task["base_commit"]):
                raise ValueError("The downloaded snapshot identifies a different commit")
        else:
            repo = work
            with tarfile.open(archive) as packed:
                packed.extractall(repo, members=(m for m in packed if ".git" not in Path(m.name).parts), filter="data")
        source_paths = set(patch_paths(task["patch"])) | set(patch_paths(patch.decode()))
        base = {name: (repo / name).read_bytes() for name in source_paths}
        read_pinned(repo / audit["original_test"], audit["original_test_sha256"])
        checks = {}
        for name, change in (("base", None), ("archived_edit", patch), ("reference", task["patch"].encode())):
            for path, body in base.items():
                (repo / path).write_bytes(body)
            if change:
                git_apply(repo, change)
            outcome = pytest_result(repo, issue, executable, assets)
            checks[name] = summary(outcome)
            if issue == "rich_3296" and name == "archived_edit":
                logs = outcome.get("details", outcome)
                combined = (logs["stdout"] + "\n" + logs["stderr"]).replace("\\", "/")
                if "rich/padding.py" in combined and "SyntaxError: unterminated f-string literal" in combined:
                    checks[name]["diagnostic"] = "SyntaxError: unterminated f-string literal in rich/padding.py"
            read_pinned(repo / audit["original_test"], audit["original_test_sha256"])
    before, observed, repaired = (checks[name] for name in ("base", "archived_edit", "reference"))
    if issue == "rich_3296":
        valid = (before["exit_code"] == repaired["exit_code"] == 0 and observed["exit_code"] in (2, 4)
                 and "diagnostic" in observed)
    else:
        valid = (before["exit_code"], observed["exit_code"], repaired["exit_code"]) == (1, 1, 0)
        valid &= "https://example.org/~folder" in before["summary"] and "https://example.org/a;b" in observed["summary"]
    if not valid:
        raise ValueError(f"The command does not isolate the edited defect on {issue}: {checks}")
    return checks


def encode_pair(row, command, tokenizer):
    quote = '<|"|>'
    before, found, call = row["text"].partition(TOOL_START)
    recorded = row["arguments"]["command"]
    expected = f"call:run_command{{command:{quote}{recorded}{quote}}}{TOOL_STOP}"
    if not found or call != expected or quote in command:
        raise ValueError("Expected an unmodified run_command argument in the captured output")
    alternative = f"call:run_command{{command:{quote}{command}{quote}}}{TOOL_STOP}"
    options = (before + found + call, before + found + alternative)
    negative, positive = [tokenizer.encode(text, add_special_tokens=False).ids for text in options]
    if any(tokenizer.decode(ids, skip_special_tokens=False) != text
           for ids, text in zip((negative, positive), options, strict=True)):
        raise ValueError("The original continuation and command alternative must round-trip")
    first = next(i for i, (a, b) in enumerate(zip(negative, positive)) if a != b)
    header = before + found + f"call:run_command{{command:{quote}"
    header_ids = tokenizer.encode(header, add_special_tokens=False).ids
    if first < len(header_ids) or negative[:len(header_ids)] != header_ids or positive[:len(header_ids)] != header_ids:
        raise ValueError("The choices must diverge inside the command argument")
    return {"tokens": row["tokens"] + negative[:first],
            "first_alternatives": {"recorded": negative[first], "diagnostic": positive[first]},
            "continuations": {"recorded": negative[first:], "diagnostic": positive[first:]},
            "observed_thought_and_action_prefix_tokens": first}


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task-index", "assets", "tokenizer", "output", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in read_pinned(args.task_index, TASK_SHA).splitlines()]
    by_id = {task["instance_id"]: task for task in tasks}
    reserved = {tasks[index]["instance_id"] for index in QUICK_30_IDX} | HOLDOUT_IDS
    snapshots = {(by_id[issue]["repo"], by_id[issue]["base_commit"]) for issue in reserved}
    audit = json.loads(read_pinned(SCOPE, SCOPE_SHA))["cases"]
    replay = {row["prompt_sha"]: row for row in json.loads(read_pinned(SEED, SEED_SHA))}
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    decoder = ToolResponseDecoder(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    records, checks = [], {}
    for issue, command in COMMANDS.items():
        task, evidence = by_id[issue], audit[issue]
        row = replay[evidence["prompt_sha256"]]
        if (task["repo"], task["base_commit"]) in snapshots or (row["issue"], row["true_role"], row["action"]) != (
            issue, "true_imm_edit_ok", "run_command"
        ):
            raise ValueError("The contrast must come from an unreserved observed post-edit command")
        checks[issue] = verify_states(issue, task, command, evidence, row, decoder, args.assets)
        records.append({"issue": issue, "prompt_sha256": row["prompt_sha"], "source_archive_sha256": evidence["snapshot_sha256"],
                        "recorded_command": row["arguments"]["command"], "diagnostic_command": command,
                        **encode_pair(row, command, tokenizer)})
    output = {"task_index_sha256": TASK_SHA, "tokenizer_sha256": TOKENIZER_SHA, "scope_audit_sha256": SCOPE_SHA,
              "records": records}
    packed = gzip.compress(json.dumps(output, separators=(",", ":")).encode(), mtime=0)
    args.output.write_bytes(packed)
    report = {"contrast_sha256": digest(packed), "cases": checks,
              "token_alternatives": {row["issue"]: row["first_alternatives"] for row in records}}
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
