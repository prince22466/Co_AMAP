"""Select complete read-result histories for the layer 41 attention replay."""

import argparse
import gzip
import json
from pathlib import Path

from tokenizers import Tokenizer

from audit_replay_failure_evidence import ToolResponseDecoder
from build_v38_feedback_replays import HERE, digest, load_inputs, read_pinned
from build_v40_attention_replays import V39, visible_source
from run_v41_query_projection import DEST as V41, FIXTURE_SHA as V41_SHA


CONTROL_IDS = {"rich_3675", "requests_6589"}


def build(task_index, tokenizer):
    decoder = ToolResponseDecoder(tokenizer)
    encoder = Tokenizer.from_file(str(tokenizer))
    v39 = json.loads((V39 / "native_summary.json").read_bytes())
    read_fixtures = json.loads(gzip.decompress(read_pinned(V39 / "fixtures.json.gz", v39["fixture_sha256"])))
    v41 = json.loads(gzip.decompress(read_pinned(V41 / "fixtures.json.gz", V41_SHA)))
    audit = json.loads((HERE / "v37_pre_submit_cpu_checks.json").read_bytes())
    _, snapshots, reserved = load_inputs(audit, task_index)

    rows = [dict(row, cohort="repair") for row in read_fixtures["rows"] if row["arm"] == "current_source"]
    rows.extend({"issue": row["issue"], "tokens": row["native_tokens"], "cohort": "working_edit",
                 "prompt_sha": row["read_prompt_sha256"], "source": row["filepath"]}
                for row in v41["validation"] if row["issue"] in CONTROL_IDS and row["alternate"] is None)
    if len(rows) != 5 or len({snapshots[r["issue"]] for r in rows}) != len(rows):
        raise ValueError("Expected three repair prompts and two distinct controls")

    for row in rows:
        if snapshots[row["issue"]] in reserved:
            raise ValueError("Reserved snapshot in attention diagnosis")
        _, span, start = visible_source(row["tokens"], decoder, encoder)
        width = span[1] - span[0]
        neutral = [start - width, start]
        if neutral[0] < 0 or not neutral[1] <= span[0] < span[1] < len(row["tokens"]):
            raise ValueError("Could not select disjoint context windows")
        row.update(source_span=span, matched_span=neutral)

    return {"task_index_sha256": audit["task_index_sha256"], "v39_fixture_sha256": v39["fixture_sha256"],
            "v41_fixture_sha256": V41_SHA, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--task-index", "--tokenizer", "--output"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args()
    fixture = build(args.task_index, args.tokenizer)
    payload = gzip.compress(json.dumps(fixture, separators=(",", ":")).encode(), mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(json.dumps({"sha256": digest(payload), "rows": [
        [r["issue"], r["cohort"], len(r["tokens"]), r["source_span"], r["matched_span"]] for r in fixture["rows"]]}))


if __name__ == "__main__":
    main()
