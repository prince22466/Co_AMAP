"""Locate changed arguments in the two verified V51 edit calls."""

import argparse
import gzip
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA
from build_v38_feedback_replays import digest, read_pinned


CORPUS_SHA = "1a7fcedf0aa63d370b414a0a00c66c1dcd1923b893b724a987c0ad516f953cc9"
FIELDS = ("filepath", "new_string")
STRING_DELIMITER = '<|"|>'


def arguments(row, branch, steps, tokenizer):
    continuation = row[f"{branch}_continuation"]
    span, = [s for s in continuation["generated_action_spans"] if s["action"] == "edit_file"]
    edit, = [step["arguments"] for step in row[steps] if step["action"] == "edit_file"]
    tokens = continuation["tokens"][span["start"]:span["stop"]]
    delimiter = tokenizer.token_to_id(STRING_DELIMITER)
    boundaries = [i for i, token in enumerate(tokens) if token == delimiter]
    decode = lambda values: tokenizer.decode(values, skip_special_tokens=False)
    previous = -1
    result = {}
    for opening, closing in zip(boundaries[::2], boundaries[1::2], strict=True):
        header = decode(tokens[previous + 1:opening])
        match = re.search(r"[,\{]([a-z_]+):$", header)
        if not match:
            raise ValueError(f"Could not locate an edit argument in {header!r}")
        arg = match[1]
        values = tokens[opening + 1:closing]
        if arg in result or decode(values) != edit[arg]:
            raise ValueError(f"Canonical token span does not match {row['issue']} {branch} {arg}")
        result[arg] = (span["start"] + opening + 1, values)
        previous = closing
    if result.keys() != {name for name, value in edit.items() if isinstance(value, str)}:
        raise ValueError("The canonical edit must include each string argument exactly once")
    return result


def changed_positions(complete, undo):
    complete_start, complete_tokens = complete
    undo_start, undo_tokens = undo
    matcher = SequenceMatcher(None, complete_tokens, undo_tokens, autojunk=False)
    complete_offsets, undo_offsets = set(), set()
    for kind, i, j, k, end in matcher.get_opcodes():
        if kind == "equal":
            continue
        # On the side skipping an insertion, score its next token at the same boundary.
        # At the end of a string this is the closing tool string delimiter.
        complete_offsets.update(range(complete_start + i, complete_start + max(i + 1, j)))
        undo_offsets.update(range(undo_start + k, undo_start + max(k + 1, end)))
    return {"completion": sorted(complete_offsets), "undo": sorted(undo_offsets)}


def cases(corpus, tokenizer):
    rows = []
    for row in corpus["rows"]:
        complete = arguments(row, "completion", "tools", tokenizer)
        undo = arguments(row, "undo", "undo_tools", tokenizer)
        fields = {field: changed_positions(complete[field], undo[field]) for field in FIELDS}
        if not all(fields["new_string"].values()):
            raise ValueError(f"No corrective code token contrast for {row['issue']}")
        rows.append({"issue": row["issue"], "completed_component": row["completed_component"],
                     "snapshot": row["snapshot"], "continuation_offsets": fields})
    return rows


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("corpus", "tokenizer", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    corpus = json.loads(gzip.decompress(read_pinned(args.corpus, CORPUS_SHA)))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    report = {"corpus_sha256": CORPUS_SHA, "tokenizer_sha256": TOKENIZER_SHA, "rows": cases(corpus, tokenizer)}
    output = (json.dumps(report, separators=(",", ":")) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    print(json.dumps({"pairs": len(report["rows"]), "sha256": digest(output)}))


if __name__ == "__main__":
    main()
