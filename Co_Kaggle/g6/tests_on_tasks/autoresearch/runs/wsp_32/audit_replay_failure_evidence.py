"""Audit which failed-test replays actually contain pytest failure details."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from build_v21_disjoint_corpus import HOLDOUT_IDS, QUICK_30_IDX
from event_funnel_analyzer import COMMAND_OUTPUT_LIMIT, parse_diagnostics_zip, pytest_failure_evidence


HERE = Path(__file__).resolve().parent
TOKENIZER_SHA = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
OBSERVED = HERE / "evals/discovery05/expanded_observed_replays.json.gz"
SEED = HERE / "checkpoints/clean_v14/real_replays_v21.json"
V25 = HERE / "evals/wsp32_v25_finalist_quick15/diagnostics.zip"
FAILED_TEST = "true_imm_real_test_fail"
EXCEPTION = re.compile(r"^\s*(?:E\s+)?([\w.]*(?:Error|Exception)):\s+\S", re.MULTILINE)
BYTE_TOKEN = re.compile(r"<0x([A-F0-9]{2})>")


class ToolResponseDecoder:
    """Decode a tool response using the pinned Gemma 4 vocabulary and decoder."""

    def __init__(self, path):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA:
            raise ValueError("Expected the pinned Kaggle E4B QAT tokenizer")
        spec = json.loads(data)
        replace, byte_decoder, fuse = spec["decoder"]["decoders"]
        if (replace["type"], byte_decoder["type"], fuse["type"]) != ("Replace", "ByteFallback", "Fuse"):
            raise ValueError("Unexpected tokenizer decoder")
        self.replace = (replace["pattern"]["String"], replace["content"])
        self.vocab = {i: text for text, i in spec["model"]["vocab"].items()}
        special = {token["content"]: token["id"] for token in spec["added_tokens"]}
        self.vocab.update((i, text) for text, i in special.items())
        self.start, self.stop = (special[tag] for tag in ("<|tool_response>", "<tool_response|>"))

    def decode(self, tokens):
        text = []
        pending = bytearray()
        for token in tokens:
            piece = self.vocab[token].replace(*self.replace)
            matched = BYTE_TOKEN.fullmatch(piece)
            if matched:
                pending.append(int(matched[1], 16))
                continue
            if pending:
                text.append(pending.decode(errors="replace"))
                pending.clear()
            text.append(piece)
        text.append(pending.decode(errors="replace"))
        return "".join(text)

    def last_command_response(self, tokens):
        start = max(i for i, token in enumerate(tokens) if token == self.start)
        stop = tokens.index(self.stop, start + 1)
        value = self.decode(tokens[start + 1:stop])
        prefix, suffix = 'response:run_command{value:<|"|>', '<|"|>}'
        if not value.startswith(prefix) or not value.endswith(suffix):
            raise ValueError("Expected the final tool response to contain run_command JSON")
        return json.loads(value[len(prefix):-len(suffix)])


def audit_development(decoder, tasks):
    snapshots = {row["instance_id"]: (row["repo"], row["base_commit"]) for row in tasks}
    protected = {snapshots[issue] for issue in HOLDOUT_IDS} | {
        snapshots[tasks[i]["instance_id"]] for i in QUICK_30_IDX
    }
    seed_raw, observed_raw = SEED.read_bytes(), OBSERVED.read_bytes()
    seed = {r["prompt_sha"]: r for r in json.loads(seed_raw) if r["true_role"] == FAILED_TEST}
    observed = {r["prompt_sha"]: r for r in json.loads(gzip.decompress(observed_raw)) if r["true_role"] == FAILED_TEST}
    for digest in seed.keys() & observed.keys():
        if any(seed[digest][field] != observed[digest][field] for field in ("issue", "tokens")):
            raise ValueError(f"Conflicting stored input for replay {digest}")
    rows = []
    for digest in sorted(seed.keys() | observed.keys()):
        row = observed.get(digest) or seed[digest]
        if snapshots[row["issue"]] in protected:
            raise ValueError("Reserved snapshot in development replay audit")
        result = decoder.last_command_response(row["tokens"])
        details = result.get("details") or result
        stdout, stderr = details.get("stdout") or "", details.get("stderr") or ""
        exceptions = set(EXCEPTION.findall(f"{stdout}\n{stderr}"))
        recorded = seed.get(digest, {}).get("text", "").split("<|tool_call>", 1)[0]
        rows.append({
            "issue": row["issue"], "prompt_sha": digest, "exit_code": details.get("exit_code"),
            "failure_evidence": pytest_failure_evidence(stdout, stderr),
            "stdout_chars": len(stdout), "stderr_chars": len(stderr),
            "observed_action": observed.get(digest, {}).get("action"), "seed_action": seed.get(digest, {}).get("action"),
            "at_output_limit": max(len(stdout), len(stderr)) >= COMMAND_OUTPUT_LIMIT,
            "seed_reasoning_mentions_exception_type": any(name in recorded for name in exceptions),
        })
    visible_submit_snapshots = {
        snapshots[row["issue"]] for row in rows if row["failure_evidence"] == "traceback"
        and (row["observed_action"] or row["seed_action"]) == "submit_patch"
    }
    return {
        "tokenizer_sha256": TOKENIZER_SHA,
        "seed_sha256": hashlib.sha256(seed_raw).hexdigest(),
        "observed_sha256": hashlib.sha256(observed_raw).hexdigest(),
        "evidence_counts": dict(Counter(row["failure_evidence"] for row in rows)),
        "visible_traceback_then_submit_snapshots": len(visible_submit_snapshots),
        "failed_test_replays": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--task-index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.task_index.read_bytes().splitlines() if line.strip()]
    development = audit_development(ToolResponseDecoder(args.tokenizer), tasks)
    benchmark = parse_diagnostics_zip(V25)
    failed = [{"issue": row["instance_id"], **test}
              for row in benchmark["episodes"] for test in row["post_edit_tests"] if "failure_evidence" in test]
    report = {"development": development, "benchmark_diagnosis": {"v25_quick15": failed}}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
