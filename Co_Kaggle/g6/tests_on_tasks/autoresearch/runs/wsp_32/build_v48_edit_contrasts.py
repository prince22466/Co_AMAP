"""Anchor code-token contrasts in repairs that passed their original pytest command."""

import argparse
import gzip
import json
from difflib import SequenceMatcher
from pathlib import Path

from audit_replay_failure_evidence import TOKENIZER_SHA
from build_v38_feedback_replays import HERE, TEMPLATE_SHA, digest, read_pinned, render_tool_extension
from build_v45_rollout_inputs import V44_SHA
from build_v48_repair_inputs import NATIVE_FIT_SHA, STYLE_PROOF_SHA
from remote_v45_repair_rollouts import MODEL_CONTEXT, TOOL_STOP, parse_call


V43_SHA = "bdda322221fd1f7aa2b755e1f8ef594668d049e234eb8061d5aa8fe8d9e4fb1d"
SOURCE_START = 'new_string:<|"|>'


def edit_code_alternative(old, new):
    """Contrast an edited source line with the previously existing code at that point."""
    old_lines, new_lines = old.splitlines(keepends=True), new.splitlines(keepends=True)

    def has_code(line):
        return bool(line.strip()) and not line.lstrip().startswith("#")

    for tag, a, b, c, d in SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        current = next((line for line in old_lines[a:b] if has_code(line)), None)
        if tag == "delete":
            if current is not None and any(has_code(line) for line in new_lines[c:]):
                return "".join([*new_lines[:c], current, *new_lines[c:]])
            continue
        if current is None:
            current = next((line for line in old_lines[b:] if has_code(line)), None)
        if current is None:
            continue
        for i in range(c, d):
            if has_code(new_lines[i]) and new_lines[i] != current:
                return "".join([*new_lines[:i], current, *new_lines[i + 1:]])
    raise ValueError("No code line supports a contrast with the previous source")


def call_prefix(template, action, args):
    extension = render_tool_extension(template, action, args, {"status": "ok"})
    stop = extension.index(TOOL_STOP) + len(TOOL_STOP)
    return extension[:stop]


def build_contrast(issue, snapshot, turn, template, encoder, kind):
    good_text = encoder.decode(turn["action_tokens"], skip_special_tokens=False)
    tool, args = parse_call(good_text)
    if tool != "edit_file" or good_text != call_prefix(template, tool, args):
        raise ValueError("Expected the canonical observed repair call")
    alternative = edit_code_alternative(args["old_string"], args["new_string"])
    alternative_text = call_prefix(template, tool, args | {"new_string": alternative})
    good = encoder.encode(good_text, add_special_tokens=False)
    bad = encoder.encode(alternative_text, add_special_tokens=False)
    different = next(i for i, (a, b) in enumerate(zip(good.ids, bad.ids)) if a != b)
    start = good_text.index(SOURCE_START) + len(SOURCE_START)
    expected_end = start + len(args["new_string"])
    lo, hi = good.offsets[different]
    if lo < start or hi > expected_end or good.ids != turn["action_tokens"]:
        raise ValueError("The code contrast must start inside the same verified replacement")
    prefix = turn["tokens"] + good.ids[:different]
    if len(prefix) >= MODEL_CONTEXT:
        raise ValueError("The paired repair exceeds the model context")
    return {"issue": issue, "snapshot": snapshot, "kind": kind, "tokens": prefix,
            "target_token": good.ids[different], "previous_source_token": bad.ids[different]}


def build(args):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    previous = json.loads(gzip.decompress(read_pinned(
        HERE / "evals/v43_verified_repairs/fixtures.json.gz", V43_SHA)))
    native = json.loads(gzip.decompress(read_pinned(
        HERE / "evals/v46_corrected_repair/rich3675_verified_trajectories.json.gz", NATIVE_FIT_SHA)))
    prior = json.loads(gzip.decompress(read_pinned(
        HERE / "evals/v44_verified_repair/fixtures.json.gz", V44_SHA)))
    heldout = json.loads(read_pinned(
        HERE / "evals/v47_localization/rich_development_style_checks.json", STYLE_PROOF_SHA))
    source_report = json.loads((HERE / "evals/v48_repair/fixture_validation.json").read_bytes())
    read_pinned(args.tokenizer, TOKENIZER_SHA)
    encoder = Tokenizer.from_file(str(args.tokenizer))
    template = Environment().from_string(read_pinned(args.chat_template, TEMPLATE_SHA).decode())

    fitting, validation, protected = [], [], []
    for row in previous["episodes"]:
        if row["split"] != "fit" and row["issue"] != "requests_6589":
            continue
        passing = row["actual_success"]
        failure = row["actual_failure"].get("details", {})
        if passing["exit_code"] != 0 or failure.get("exit_code") not in (1, 2, 4):
            raise ValueError("Expected a verified repair of the same failed pytest check")
        issue = row["issue"]
        snapshot = [row["repo"], row["base_commit"]]
        repair = next(turn for turn in reversed(row["turns"]) if turn["action"] == "edit_file")
        contrast = build_contrast(issue, snapshot, repair, template, encoder, "executed_reference_repair")
        if row["split"] == "fit":
            fitting.append(contrast)
            protected.append(next(turn for turn in row["turns"] if turn["role"] == "after_passing_rerun") | {"issue": issue})
        else:
            validation.append(contrast)

    repair = native["trajectories"]["random"]
    if repair["outcome"] != "verified_repair" or repair["turns"][-1]["after_fixed_pytest_exit"] != 0:
        raise ValueError("Expected the verified native repair")
    correction = next(turn for turn in reversed(repair["turns"]) if turn["action"] == "edit_file")
    fitting.append(build_contrast(native["issue"], native["development_snapshot"], correction,
                                  template, encoder, "observed_native_repair"))
    protected.append(repair["turns"][-1] | {"issue": native["issue"]})

    valid = {tuple(row["snapshot"]) for row in validation} | {tuple(row["snapshot"]) for row in heldout["cases"].values()}
    fitted = {tuple(row["snapshot"]) for row in fitting}
    if fitted & valid or fitted != {tuple(snapshot) for snapshot in source_report["fitting_snapshots"]}:
        raise ValueError("The edit contrasts must match the verified snapshot-disjoint rollout split")
    data = {"fitting": fitting, "validation": validation, "fitting_protection": protected,
            "validation_protection": prior["preservation"], "tokenizer_sha256": TOKENIZER_SHA,
            "verified_native_sha256": NATIVE_FIT_SHA, "reference_repairs_sha256": V43_SHA}
    packed = gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(packed)
    print(json.dumps({"sha256": digest(packed),
                      "fitting": [row["issue"] for row in fitting], "validation": [row["issue"] for row in validation]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "chat-template", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
