"""Build source-copy probes from development rereads and their subsequent edits."""

import argparse
import gzip
import json
from difflib import SequenceMatcher
from pathlib import Path

from tokenizers import Tokenizer

from audit_replay_failure_evidence import ToolResponseDecoder
from build_v38_feedback_replays import HERE, digest, load_inputs, read_pinned


V39 = HERE / "evals/v39_reread"
READ_PREFIX = 'response:read_file{value:<|"|>'
READ_SUFFIX = '<|"|>}'
CALL = '<|tool_call>call:edit_file{'


def visible_source(tokens, decoder, encoder):
    start = max(i for i, token in enumerate(tokens) if token == decoder.start)
    stop = tokens.index(decoder.stop, start + 1)
    payload = decoder.decode(tokens[start + 1:stop])
    if not payload.startswith(READ_PREFIX) or not payload.endswith(READ_SUFFIX):
        raise ValueError("Expected a read_file result immediately before the edit")
    result = json.loads(payload[len(READ_PREFIX):-len(READ_SUFFIX)])
    source = result["content"]
    # Select the content using offsets from the original serialized read.
    escaped = next(
        text for ascii_only in (True, False)
        if (text := json.dumps(source, ensure_ascii=ascii_only)) in payload
    )
    offset = payload.index(escaped)
    encoding = encoder.encode(payload, add_special_tokens=False)
    if encoding.ids != tokens[start + 1:stop]:
        raise ValueError("The recorded tool response changed on retokenization")
    hit = [i + start + 1 for i, (left, right) in enumerate(encoding.offsets)
           if right > offset + 1 and left < offset + len(escaped) - 1]
    if not hit or result["is_truncated"]:
        raise ValueError("Expected a complete and nonempty source slice")
    return source, [hit[0], hit[-1] + 1], start


def current_text(visible, stale):
    """Use only visible lines to align a stale block with its current version."""
    if stale in visible:
        return stale, 1.0
    lines = visible.splitlines()
    count = len(stale.splitlines())
    stale_lines = set(stale.splitlines()) - {""}
    candidates = []
    for i in range(len(lines)):
        for end in range(i + max(1, count - 5), min(i + count + 6, len(lines) + 1)):
            section = lines[i:end]
            if len(set(section) & stale_lines) < 2:
                continue
            text = "\n".join(section)
            if stale.endswith("\n"):
                text += "\n"
            ratio = SequenceMatcher(None, stale, text, autojunk=False).ratio()
            candidates.append((ratio, text))
    candidates = sorted(set(candidates), reverse=True)
    if not candidates or candidates[0][0] < 0.75:
        return None, 0.0
    score, text = candidates[0]
    if len(candidates) > 1 and score - candidates[1][0] < 0.008:
        return None, score
    return text, score


def probe(row, argument, issue, decoder, encoder, cohort, reference=None):
    tokens = row["tokens"]
    source, span, response_start = visible_source(tokens, decoder, encoder)
    stale = argument["old_string"]
    if reference is None:
        current, score = current_text(source, stale)
    else:
        if source.count(reference) != 1:
            raise ValueError("Expected a unique manually aligned block in this reread")
        current = reference
        score = SequenceMatcher(None, stale, current, autojunk=False).ratio()
    if current is None:
        return None
    command = CALL + 'filepath:<|"|>' + argument["filepath"] + '<|"|>,old_string:<|"|>'
    delimiter = '<|"|>'
    full = [encoder.encode(command + text + delimiter, add_special_tokens=False).ids for text in (current, stale)]
    prefix_plan = encoder.encode(command, add_special_tokens=False).ids
    if any(seq[:len(prefix_plan)] != prefix_plan for seq in full):
        raise ValueError("The old_string delimiter did not preserve the call prefix")
    if current == stale:
        at = len(prefix_plan) + 4
        preferred, alternate = full[0][at], None
    else:
        at = next(i for i, (a, b) in enumerate(zip(*full)) if a != b)
        preferred, alternate = full[0][at], full[1][at]
    if at >= len(full[0]):
        raise ValueError("Source-copy probe split outside its argument")
    width = span[1] - span[0]
    matched = [response_start - width, response_start]
    if matched[0] < 0 or matched[1] > span[0]:
        raise ValueError("Could not match the source window with prior context")
    return {
        "issue": issue, "cohort": cohort, "source_span": span, "matched_span": matched,
        "tokens": tokens + full[0][:at], "expected": preferred, "alternate": alternate,
        "match_similarity": round(score, 5), "read_prompt_sha256": row["prompt_sha"],
        "reference_is_from_visible_source": current in source,
        "expected_text": decoder.decode([preferred]),
        "alternate_text": decoder.decode([alternate]) if alternate is not None else None,
    }


def build(task_index, tokenizer):
    decoder = ToolResponseDecoder(tokenizer)
    encoder = Tokenizer.from_file(str(tokenizer))
    audited = json.loads((V39 / "archived_edit_error_audit.json").read_bytes())
    native = json.loads((V39 / "native_summary.json").read_bytes())
    if native["recorded_actions"][0] != native["recorded_actions"][1]:
        raise ValueError("V39 native comparison was unstable")
    packed = read_pinned(V39 / "fixtures.json.gz", native["fixture_sha256"])
    fixtures = json.loads(gzip.decompress(packed))
    source_report = json.loads((HERE / "v37_pre_submit_cpu_checks.json").read_bytes())
    _, snapshots, protected = load_inputs(source_report, task_index)
    recorded = {}
    for source in audited["source_replays"]:
        raw = read_pinned(HERE / source["path"], source["sha256"])
        for row in json.loads(gzip.decompress(raw)):
            prior = recorded.setdefault(row["prompt_sha"], row)
            if prior != row:
                raise ValueError("Conflicting records for an observed prompt")
    rows = []
    for entry in audited["same_file_followup_edit_text_checks"]:
        issue = entry["issue"]
        if snapshots[issue] in protected:
            continue
        read = recorded[entry["read_prompt_sha256"]]
        follow_up = recorded[entry["next_edit_prompt_sha256"]]
        if (follow_up["tokens"][:len(read["tokens"])] != read["tokens"]
                or follow_up["action"] != "edit_file" or read["issue"] != issue or follow_up["issue"] != issue):
            raise ValueError("Archived read/edit pair does not match")
        row = probe(follow_up, follow_up["arguments"], issue, decoder, encoder, "archived")
        if row is not None:
            rows.append(row)
    actions = {(x["issue"], x["arm"]): x for x in native["recorded_actions"][0]}
    for row in fixtures["rows"]:
        issue, arm = row["issue"], row["arm"]
        if arm != "current_source" or actions[issue, arm]["action"] != "edit_file":
            continue
        if snapshots[issue] in protected:
            raise ValueError("Reserved snapshot in the V39 fixtures")
        measured = probe(row, actions[issue, arm]["arguments"], issue, decoder, encoder, "v39")
        if measured is not None:
            rows.append(measured)
    # Retain the strongest alignment per snapshot to avoid counting retries as replication.
    unique = {}
    for row in sorted(rows, key=lambda item: -item["match_similarity"]):
        if row["reference_is_from_visible_source"]:
            unique.setdefault(snapshots[row["issue"]], row)
    return {"task_index_sha256": source_report["task_index_sha256"], "v39_fixture_sha256": native["fixture_sha256"],
            "archived_source_replays": audited["source_replays"], "rows": list(unique.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--task-index", "--tokenizer", "--output"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    fixture = build(args.task_index, args.tokenizer)
    payload = gzip.compress(json.dumps(fixture, separators=(",", ":")).encode(), mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(json.dumps({"sha256": digest(payload), "probes": [
        {key: value for key, value in row.items() if key != "tokens"} for row in fixture["rows"]]}))


if __name__ == "__main__":
    main()
