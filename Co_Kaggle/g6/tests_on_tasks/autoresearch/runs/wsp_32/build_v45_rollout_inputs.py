"""Pack only the observed starting state and test files for held-out repair rollouts."""

import argparse
import gzip
import json
import zipfile
from pathlib import Path

from audit_replay_failure_evidence import ToolResponseDecoder
from build_v38_feedback_replays import HERE, TEMPLATE_SHA, digest, load_inputs, observed_diff, read_pinned
from build_v43_verified_repairs import AUDIT_SHA, patch_paths


V44_SHA = "549f2c95a0cf00823827a3113bf018ab236df2fd44c3726f84e7ab9e2a930b99"
NATIVE_FAILURE = "d3bff2886b643abee1b78600bb661fac0d6f75b911797a11c51948fffa478ec1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("task-index", "tokenizer", "chat-template", "snapshots", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads(gzip.decompress(read_pinned(HERE / "evals/v44_verified_repair/fixtures.json.gz", V44_SHA)))
    audit = json.loads(read_pinned(HERE / "v37_pre_submit_cpu_checks.json", AUDIT_SHA))
    observed, sources, reserved = load_inputs(audit, args.task_index)
    tasks = {t["instance_id"]: t for t in map(json.loads, args.task_index.read_bytes().splitlines())}
    decoder = ToolResponseDecoder(args.tokenizer)
    trained = {sources[e["issue"]] for e in fixture["episodes"] if e["split"] == "fit"}

    native = observed[NATIVE_FAILURE]
    if native["action"] != "submit_patch":
        raise ValueError("Expected the archived premature native submission")
    controls = [*fixture["preservation"], {"issue": native["issue"], "role": "archived_failed_test",
                                         "action": native["action"], "tokens": native["tokens"]}]
    cases = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("chat_template.jinja", read_pinned(args.chat_template, TEMPLATE_SHA))
        for episode in fixture["episodes"]:
            if episode["split"] != "validation":
                continue
            issue = episode["issue"]
            task = tasks[issue]
            initial = observed[episode["initial_prompt_sha256"]]
            delta = observed_diff(initial, decoder, {"changed_file": initial["filepath"],
                                  "observed_diff_sha256": episode["observed_edit_diff_sha256"]})
            test = task["test_patch"]
            if set(patch_paths(test)) != set(episode["test_sha256"]):
                raise ValueError("The held-out test paths differ from the executed fixture")
            archive = args.snapshots / f"wsp32-v43-{issue}/source.zip"
            bundle.writestr(f"snapshots/{issue}.zip", read_pinned(archive, episode["source_archive_sha256"]))
            bundle.writestr(f"snapshots/{issue}.observed.patch", delta)
            bundle.writestr(f"snapshots/{issue}.tests.patch", test)
            cases.append({key: episode[key] for key in ("issue", "base_commit", "command", "test_sha256",
                                                       "initial_source_sha256", "initial_prompt_sha256")}
                         | {"tokens": initial["tokens"]})
        if len(cases) != 2 or len(controls) != 7 or any(sources[r["issue"]] in reserved | trained for r in cases + controls):
            raise ValueError("Rollout prompts must be disjoint from fitting and reserved snapshots")
        bundle.writestr("rollouts.json", json.dumps({"source_fixture_sha256": V44_SHA, "cases": cases, "controls": controls}))
    print(json.dumps({"sha256": digest(args.output.read_bytes()), "cases": len(cases), "controls": len(controls)}))


if __name__ == "__main__":
    main()
