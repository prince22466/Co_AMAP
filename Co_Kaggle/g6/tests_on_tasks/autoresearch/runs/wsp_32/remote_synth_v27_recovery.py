"""Fit and calibrate a file-reread direction for repeated edit errors on development tasks."""

import argparse
import gzip
import hashlib
import json
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors.torch import load, load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from build_v21_disjoint_corpus import DISCOVERY_19, HOLDOUT_IDS, QUICK_30_IDX
from harvest_and_rank_v2 import DATA, ROOT, attach_adapter
from recipe import compile_explicit
from remote_synth_v21_fsm import solve_alphaedit_v21


V25_BASE = "V25_pure39_41_soft"
ACTION_NAMES = ("read_file", "edit_file", "run_command", "submit_patch")
CALL = "<|tool_call>call:"
NEUTRAL = f"<|channel>thought\nI need to choose the next tool.<channel|>{CALL}"
PRESERVE_ROLES = {
    "turn1_init", "true_imm_edit_ok", "true_imm_read_full", "true_imm_test_pass", "true_imm_real_test_fail",
}


def select_cases(rows, allowed_issues=DISCOVERY_19, *, require_suffix=True):
    failures = []
    preservation = []
    seen = set()
    for row in rows:
        role, action = row["true_role"], row["action"]
        if row["issue"] not in allowed_issues or action not in ACTION_NAMES:
            continue
        if require_suffix and CALL not in row.get("text", ""):
            continue
        if role == "true_imm_edit_err" and action == "edit_file":
            previous_file = row.get("filepath")
            next_file = row.get("arguments", {}).get("filepath")
            failed_same_file = (
                isinstance(previous_file, str) and isinstance(next_file, str)
                and previous_file.removeprefix("./") == next_file.removeprefix("./")
                and row.get("outcome_error_type") == "FileEditError"
            )
            if require_suffix or failed_same_file:
                failures.append(row)
                continue
        recovered_edit = not require_suffix and action == "edit_file" and row.get("outcome_status") == "ok"
        recovered_read = action == "read_file" and (require_suffix or row.get("outcome_status") == "ok")
        recovery = role == "true_imm_edit_err" and (recovered_read or recovered_edit)
        key = (row["issue"], role, action if recovery and not require_suffix else None)
        if key not in seen and (role in PRESERVE_ROLES or recovery):
            seen.add(key)
            preservation.append(row)
    return failures, preservation


def reconcile_observed(failures, preservation, observed):
    successful_edits = {row["prompt_sha"] for row in observed
                        if row["true_role"] == "true_imm_edit_err" and row["action"] == "edit_file"
                        and row.get("outcome_status") == "ok"}
    failures_to_preserve = [row for row in failures if row["prompt_sha"] in successful_edits]
    return (
        [row for row in failures if row["prompt_sha"] not in successful_edits],
        preservation + [{**row, "true_role": "true_imm_recovered_edit"} for row in failures_to_preserve],
        len(failures_to_preserve),
    )


def fit_detector(positive, negative, *, balance_preservation=False):
    by_issue = defaultdict(list)
    for issue, vector in positive:
        by_issue[issue].append(vector)
    by_role = defaultdict(list)
    if balance_preservation:
        by_issue_role = defaultdict(list)
        for issue, role, vector in negative:
            by_issue_role[issue, role].append(vector)
        for (_, role), vectors in by_issue_role.items():
            by_role[role].append(torch.stack(vectors).mean(dim=0))
    else:
        for _, role, vector in negative:
            by_role[role].append(vector)
    means = torch.stack([torch.stack(vectors).mean(dim=0) for vectors in by_issue.values()])
    groups = [(torch.stack(vectors), 35.0) for vectors in by_role.values()]
    direction, _ = solve_alphaedit_v21(means, groups, lam_rel=0.20)
    projected = means @ direction
    scale = float(projected.median())
    if scale <= 0.0:
        raise ValueError("The fitted detector has no positive median response to failed edits")
    return (direction / scale).bfloat16()


def tool_readout(tokenizer, model, language_model, layer, action_ids):
    embedding = model.get_output_embeddings().weight.detach()
    normalizer = language_model.norm.weight.detach().float().cpu()
    normalizer = normalizer if normalizer.mean().abs() > 0.25 else 1.0 + normalizer
    scale = layer.post_feedforward_layernorm.weight.detach().float().cpu()
    protected = {action_ids[name] for name in ("run_command", "submit_patch")}
    for text in ('<|tool_call>', '<tool_call|>', '<|channel>', '<channel|>', '<|turn>', '<turn|>', '<|"|>',
                 '{', '}', ':', ',', '    ', '\n', 'def', 'self', 'return'):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) == 1:
            protected.add(tokens[0])
    protected.difference_update(action_ids[name] for name in ("read_file", "edit_file"))
    guard = embedding[sorted(protected)].float().cpu() * normalizer * scale
    guard = guard / guard.norm(dim=1, keepdim=True).clamp_min(1e-8)
    q, _ = torch.linalg.qr(guard.T, mode="reduced")
    action = embedding[[action_ids["read_file"], action_ids["edit_file"]]].float().cpu() * normalizer
    action = action / action.norm(dim=1, keepdim=True).clamp_min(1e-8)
    write = (action[0] - action[1]) * scale
    write = write - q @ (q.T @ write)
    return write / write.norm().clamp_min(1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=("champion", "v25"), required=True)
    parser.add_argument("--observed-corpus", type=Path, help="Use the expanded observed development corpus for V28 fitting.")
    parser.add_argument("--recovery-layer", type=int, choices=(36, 41), default=36,
                        help="Use layer 41 for the V29 final-layer comparison.")
    parser.add_argument("--protect-natural-dispatch", action="store_true",
                        help="Fit V30 preservation controls at the original tool dispatch as well as the matched suffix.")
    args = parser.parse_args()
    layer_index = args.recovery_layer
    if layer_index == 41 and (args.baseline != "champion" or args.observed_corpus is None):
        parser.error("V29 requires the champion baseline and the observed corpus")
    if args.protect_natural_dispatch and (layer_index != 36 or args.baseline != "champion" or args.observed_corpus is None):
        parser.error("V30 requires layer 36, the champion baseline, and the observed corpus")
    benchmark = [json.loads(line) for line in (DATA / "tasks.jsonl").read_text().splitlines() if line]
    snapshots = {row["instance_id"]: (row["repo"], row["base_commit"]) for row in benchmark}
    protected = {snapshots[benchmark[i]["instance_id"]] for i in QUICK_30_IDX} | {snapshots[i] for i in HOLDOUT_IDS}
    if protected & {snapshots[i] for i in DISCOVERY_19}:
        raise ValueError("Development replays overlap an evaluation snapshot")

    version = "v28" if args.observed_corpus else "v27"
    if layer_index == 41:
        version = "v29"
    if args.protect_natural_dispatch:
        version = "v30"
    replay = ROOT / "harvest32/clean_v21/real_replays.json"
    failures, preservation = select_cases(json.loads(replay.read_text()))
    fit_failures, fit_preservation = failures.copy(), preservation.copy()
    observed_sha = None
    recovered_seed_edits = 0
    if args.observed_corpus:
        corpus = args.observed_corpus.read_bytes()
        observed_sha = hashlib.sha256(corpus).hexdigest()
        extended = json.loads(gzip.decompress(corpus) if args.observed_corpus.suffix == ".gz" else corpus)
        indexed = {r["issue"] for r in extended}
        if not indexed or indexed - snapshots.keys() or protected & {snapshots[i] for i in indexed}:
            raise ValueError("Observed recovery corpus contains an unknown or reserved snapshot")
        failures, preservation, recovered_seed_edits = reconcile_observed(failures, preservation, extended)
        fit_failures, fit_preservation = failures.copy(), preservation.copy()
        seen = {r["prompt_sha"] for r in fit_failures + fit_preservation}
        extra_fails, extra_controls = select_cases(
            (r for r in extended if r["prompt_sha"] not in seen), indexed, require_suffix=False,
        )
        fit_failures.extend(extra_fails)
        fit_preservation.extend(extra_controls)
    if len({row["issue"] for row in failures}) < 3:
        raise ValueError("Need failed edit histories from at least three development tasks for calibration")

    assets = json.loads((ROOT / "assets.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(assets["model"], local_files_only=True)
    call = tokenizer.encode(CALL, add_special_tokens=False)
    action_ids = {}
    for name in ACTION_NAMES:
        sequence = tokenizer.encode(f"{CALL}{name}{{", add_special_tokens=False)
        if sequence[:len(call)] != call or len(sequence) <= len(call):
            raise ValueError(f"Cannot align tool action boundary for {name}")
        action_ids[name] = sequence[len(call)]
    if len(set(action_ids.values())) != len(action_ids):
        raise ValueError("Tool actions are not separable at the selected token boundary")

    champion_zip = ROOT / "champion.zip"
    with zipfile.ZipFile(champion_zip) as z:
        baseline = load(z.read("adapters/wsp_r1/adapter_model.safetensors"))
    factors = {}
    if args.baseline == "v25":
        v25 = ROOT / "harvest32/v25_matched39_41"
        factors = load_file(str(v25 / f"fac_{V25_BASE}.safetensors"))
        baseline = load_file(str(v25 / "adapters" / f"{V25_BASE}_candidate" / "adapter_model.safetensors"))

    model = AutoModelForCausalLM.from_pretrained(
        assets["model"], dtype=torch.bfloat16, device_map="cuda", local_files_only=True, low_cpu_mem_usage=True,
    ).eval()
    lm = getattr(model.model, "language_model", model.model)
    attach_adapter(lm.layers, baseline)
    layer = lm.layers[layer_index]
    layer_proj = layer.mlp.down_proj
    wanted = list(action_ids.values())

    def tokens(row, matched):
        text = NEUTRAL if matched else row["text"].split(CALL, 1)[0] + CALL
        suffix = tokenizer.encode(text, add_special_tokens=False)
        if suffix[-len(call):] != call or len(suffix) >= 4096:
            raise ValueError("Replay does not end at the tool action boundary")
        return row["tokens"][-(4096 - len(suffix)):] + suffix

    def forward(ids, transform=None):
        probe = {}

        def hook(_module, inputs, output):
            probe["input"] = inputs[0][0, -1].detach().float().cpu()
            probe["norm"] = float(output[0, -1].float().norm())
            return transform(inputs[0], output) if transform is not None else None

        h = layer_proj.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                batch = torch.tensor([ids], device=model.device)
                result = model(input_ids=batch, use_cache=False, logits_to_keep=1)
                logits = result.logits[0, -1, wanted].float().cpu()
        finally:
            h.remove()
        return ACTION_NAMES[int(logits.argmax())], probe

    positive, negative, norms = [], [], []
    for row in fit_failures:
        _, sample = forward(tokens(row, matched=True))
        positive.append((row["issue"], sample["input"]))
        norms.append(sample["norm"])
    for row in fit_preservation:
        _, sample = forward(tokens(row, matched=True))
        negative.append((row["issue"], row["true_role"], sample["input"]))
    print(f"Harvested {len(positive)} failed edits and {len(negative)} preservation histories", flush=True)

    natural_actions = {}
    calibration_issues = {row["issue"] for row in failures}
    if args.protect_natural_dispatch:
        for row in preservation:
            action, sample = forward(tokens(row, matched=False))
            natural_actions[row["prompt_sha"]] = action
            if action == row["action"]:
                negative.append((row["issue"], f"{row['true_role']}_natural_dispatch", sample["input"]))
        calibration_issues.update(row["issue"] for row in preservation)

    options = {"balance_preservation": args.observed_corpus is not None}
    all_fit = fit_detector(positive, negative, **options)
    by_issue = {
        issue: fit_detector([pair for pair in positive if snapshots[pair[0]] != snapshots[issue]],
                            [entry for entry in negative if snapshots[entry[0]] != snapshots[issue]], **options)
        for issue in sorted(calibration_issues)
    }
    direction = tool_readout(tokenizer, model, lm, layer, action_ids)
    typical = float(torch.tensor(norms).median())
    failure_rows = [row for row in failures if forward(tokens(row, matched=False))[0] == "edit_file"]
    if args.protect_natural_dispatch:
        preserve_rows = [row for row in preservation if natural_actions[row["prompt_sha"]] == row["action"]]
        print(f"Added {len(preserve_rows)} natural dispatch controls for leave-one-snapshot-out calibration", flush=True)
    else:
        preserve_rows = [row for row in preservation if forward(tokens(row, matched=False))[0] == row["action"]]
    stats = []
    for gain in (0.06, 0.10, 0.16, 0.24):
        column = (gain * typical * direction).to(model.device, torch.bfloat16)

        def next_action(row, detector):
            detector = detector.to(model.device)
            def apply(inputs, output):
                return output + (inputs @ detector).unsqueeze(-1) * column
            return forward(tokens(row, matched=False), apply)[0]

        recoveries = [row["issue"] for row in failure_rows if next_action(row, by_issue[row["issue"]]) == "read_file"]
        regressions = Counter(
            row["true_role"] for row in preserve_rows
            if next_action(row, by_issue[row["issue"]] if args.protect_natural_dispatch else all_fit) != row["action"]
        )
        result = dict(gain=gain, recovery_cases=len(recoveries), recovered_issues=sorted(set(recoveries)),
                      preservation_cases=len(preserve_rows), regressions=dict(regressions))
        stats.append(result)
        print(json.dumps(result), flush=True)

    acceptable = [s for s in stats if s["recovery_cases"] and not s["regressions"].get("true_imm_test_pass")
                  and not s["regressions"].get("true_imm_recovered_edit")
                  and sum(s["regressions"].values()) <= 1]
    destination = ROOT / f"harvest32/{version}_recovery_{args.baseline}"
    manifest = dict(baseline=args.baseline, recovery_layer=layer_index,
                    fit_failure_cases=len(fit_failures), fit_preservation_cases=len(fit_preservation),
                    fit_failure_issues=len({row["issue"] for row in fit_failures}), replayed_edit_cases=len(failure_rows),
                    calibrations=stats, compiled=[])
    if observed_sha is not None:
        manifest["observed_corpus_sha256"] = observed_sha
        manifest["successful_seed_edits_preserved"] = recovered_seed_edits
    if args.protect_natural_dispatch:
        manifest["fit_natural_dispatch_controls"] = len(preserve_rows)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / version
        stage.mkdir()
        if acceptable:
            chosen = max(acceptable, key=lambda s: (len(s["recovered_issues"]), s["recovery_cases"], -s["gain"]))
            col = (chosen["gain"] * typical * direction).bfloat16()
            generator = torch.Generator().manual_seed(31)
            random_row = all_fit[torch.randperm(all_fit.numel(), generator=generator)]
            random_col = col[torch.randperm(col.numel(), generator=generator)]
            random_col = random_col * (2 * torch.randint(2, (col.numel(),), generator=generator) - 1)
            controls = {"candidate": (all_fit, col), "random": (random_row, random_col)}
            for control, (a, b) in controls.items():
                name = f"{version.upper()}_recovery{layer_index}_{control}"
                path = stage / f"fac_{name}.safetensors"
                save_file({**factors, f"{layer_index}.A": a, f"{layer_index}.B": b}, str(path))
                out = stage / "adapters" / name
                info = compile_explicit(champion_zip, path, out, rank=1)
                restored = load_file(str(out / "adapter_model.safetensors"))
                if any(not torch.equal(value, restored[key]) for key, value in baseline.items()):
                    raise ValueError("Compiled recovery candidate changed a baseline layer")
                manifest["compiled"].append(dict(adapter=name, sha256=info["adapter_sha256"], control=control))
            manifest["selected_gain"] = chosen["gain"]
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(destination)


if __name__ == "__main__":
    main()
