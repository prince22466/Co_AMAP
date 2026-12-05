"""Split source-copy probes by snapshot and preserve native edit and submit prompts."""

import argparse
import gzip
import json
from pathlib import Path

from tokenizers import Tokenizer

from audit_replay_failure_evidence import ToolResponseDecoder
from build_v38_feedback_replays import HERE, digest, load_inputs, read_pinned
from build_v40_attention_replays import V39, probe, visible_source


V40_FIXTURE = HERE / "evals/v40_source_attention/fixtures.json.gz"
V40_SHA = "81e8c7cff1c12fb44316d22c27faba923f6a6cf3f2c87f27c78241918c2d0441"
VISIBLE_ANCHORS = {
    "a05b1523f7": "\n".join((
        "            # Update history and keep track of redirects.",
        "            # resp.history must ignore the original request in this loop",
        "            resp.history = hist[:]",
        "            hist.append(resp)",
    )),
    "f6172c7c7e": "\n".join((
        "        if isinstance(data, Iterable) and not isinstance(",
        "            data, (str, bytes, list, tuple, Mapping)",
    )),
}


def build(task_index, tokenizer):
    fit = json.loads(gzip.decompress(read_pinned(V40_FIXTURE, V40_SHA)))
    native = json.loads((V39 / "native_summary.json").read_bytes())
    v39 = json.loads(gzip.decompress(read_pinned(V39 / "fixtures.json.gz", native["fixture_sha256"])))
    source = json.loads((HERE / "v37_pre_submit_cpu_checks.json").read_bytes())
    _, snapshots, reserved = load_inputs(source, task_index)
    trained = {snapshots[row["issue"]] for row in fit["rows"]}
    if trained & reserved:
        raise ValueError("Fit data overlaps a reserved snapshot")
    decoder = ToolResponseDecoder(tokenizer)
    encoder = Tokenizer.from_file(str(tokenizer))
    call_id = encoder.token_to_id("<|tool_call>")

    history = {}
    for archive in fit["archived_source_replays"]:
        data = read_pinned(HERE / archive["path"], archive["sha256"])
        for row in json.loads(gzip.decompress(data)):
            if snapshots[row["issue"]] not in reserved | trained:
                history.setdefault(row["prompt_sha"], row)
    reads = {tuple(row["tokens"]): row for row in history.values()
             if row["action"] == "read_file" and row["outcome_status"] == "ok"}
    matches = {}
    for row in history.values():
        arguments = row["arguments"]
        if (row["action"] != "edit_file" or not arguments.get("old_string")
                or row["outcome_status"] not in ("ok", "error")):
            continue
        tokens = row["tokens"]
        start = max((i for i, token in enumerate(tokens) if token == decoder.start), default=0)
        call = max((i for i, token in enumerate(tokens[:start]) if token == call_id), default=0)
        read = reads.get(tuple(tokens[:call]))
        if read is None or read["issue"] != row["issue"] or arguments["filepath"] != read["filepath"]:
            continue
        stop = tokens.index(decoder.stop, start + 1)
        payload = decoder.decode(tokens[start + 1:stop])
        if '"is_truncated": true' in payload:
            continue
        reference = VISIBLE_ANCHORS.get(row["prompt_sha"][:10])
        measured = probe(row, arguments, row["issue"], decoder, encoder, "separate_snapshot", reference)
        if measured is None or not measured["reference_is_from_visible_source"]:
            continue
        control = measured["alternate"] is None
        if control != (row["outcome_status"] == "ok"):
            continue
        key = (snapshots[row["issue"]], control)
        prior = matches.get(key)
        if prior is None or prior["match_similarity"] < measured["match_similarity"]:
            measured["alignment"] = "reviewed" if reference is not None else "automatic"
            measured["native_tokens"] = row["tokens"]
            measured["source"], measured["source_span"], _ = visible_source(tokens, decoder, encoder)
            measured["filepath"] = arguments["filepath"]
            matches[key] = measured

    controls = [row for row in v39["rows"] if row["arm"].startswith("control_")
                and snapshots[row["issue"]] not in reserved | trained]
    target_native = [row for row in v39["rows"] if row["arm"] == "current_source"
                     and snapshots[row["issue"]] not in reserved | trained]
    validation = list(matches.values())
    if any(snapshots[row["issue"]] in reserved | trained for row in validation + controls + target_native):
        raise ValueError("A validation snapshot is reserved or used for fitting")
    return {"fit": fit["rows"], "validation": validation, "native_controls": controls,
            "native_repair_cases": target_native, "task_index_sha256": source["task_index_sha256"],
            "fit_fixture_sha256": V40_SHA, "v39_fixture_sha256": native["fixture_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--task-index", "--tokenizer", "--output"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args()
    fixture = build(args.task_index, args.tokenizer)
    payload = gzip.compress(json.dumps(fixture, separators=(",", ":")).encode(), mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(json.dumps({"sha256": digest(payload), "counts": {key: len(fixture[key]) for key in
        ("fit", "validation", "native_controls", "native_repair_cases")}, "validation": [
        [row["issue"], row["expected_text"], row["alternate_text"], row["match_similarity"]]
        for row in fixture["validation"]]}))


if __name__ == "__main__":
    main()
