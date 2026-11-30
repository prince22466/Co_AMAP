"""Program a sparse layer 35 repair gate using executed development failures."""

import argparse
import gzip
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from recipe import KEY_PREFIX_FMT, compile_explicit
from remote_v31_measured_repair import CALL, CHAMPION_SHA, load_replay


LAYER = 35
SPARSITY = 128
RIDGE = 0.3
CALIBRATION_FRACTION = 0.04
MAX_WRITE_FRACTION = 0.08
RANDOM_SEED = 44
FIT_ROLES = ("after_failed_test", "after_current_source", "after_final_source_edit", "after_passing_rerun")
ARMS = ("candidate", "random")


def rows_for(episodes, split):
    rows = []
    for episode in episodes:
        if episode["split"] != split:
            continue
        for role in FIT_ROLES:
            turn = next(row for row in episode["turns"] if row["role"] == role)
            rows.append({"issue": episode["issue"], "role": role, "action": turn["action"],
                         "tokens": turn["tokens"], "action_tokens": turn["action_tokens"]})
    return rows


def dispatch_ids(row, boundary):
    if "action_tokens" in row and row["action_tokens"][:len(boundary)] != boundary:
        raise ValueError("Replay uses a different Gemma tool-call boundary")
    return row["tokens"] + boundary


def model_logits(model, adapter_layer, ids, action_ids, edit=None):
    def add_update(_module, args, output):
        a, b = edit
        return output + (args[0] @ a.T) @ b.T

    hook = adapter_layer.register_forward_hook(add_update) if edit is not None else nullcontext()
    input_ids = torch.tensor([ids], device=model.device)
    with hook:
        logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits
    return logits[0, -1, action_ids].float().cpu()


def harvest(model, adapter_layer, row, boundary, action_ids):
    tokens = dispatch_ids(row, boundary)
    stop = len(row["tokens"]) - 1
    positions = [*range(768, stop - 64, 768), stop, len(tokens) - 1]
    states = {}

    def collect(_module, args, output):
        states["inputs"] = args[0][0, positions].float().cpu()
        states["writes"] = output[0, positions[-2:]].float().cpu()

    with adapter_layer.register_forward_hook(collect):
        logits = model_logits(model, adapter_layer, tokens, action_ids)
    return {**row, **states, "ids": tokens, "logits": logits}


def fit_read_factor(states):
    positives, protected, history = [], [], []
    for row in states:
        history.append(row["inputs"][:-2])
        (positives if row["role"] == "after_failed_test" else protected).append(row["inputs"][-2:])
    positive = torch.cat(positives)
    control = torch.cat(protected)
    other = torch.cat(history)
    inputs = torch.cat((positive, control * (2 * len(positive) / len(control)) ** 0.5,
                        other * (2 * len(positive) / len(other)) ** 0.5))
    desired = torch.cat((torch.ones(len(positive)), torch.zeros(len(inputs) - len(positive))))
    # Keep shared positive coordinates and avoid features already active in matched controls.
    mean = positive.mean(dim=0)
    contrast = mean - control.mean(dim=0)
    selectivity = mean * contrast / inputs.square().mean(dim=0).clamp_min(1e-9)
    support = selectivity.topk(SPARSITY).indices
    design = inputs[:, support]
    gram = design.T @ design
    selected = torch.linalg.solve(gram + torch.eye(SPARSITY) * gram.diag().mean() * RIDGE, design.T @ desired)
    gate = torch.zeros(inputs.shape[1])
    gate[support] = selected
    read = gate.bfloat16()
    return read, {"failure_gate": (positive @ read.float()).tolist(),
                  "control_gate_rms": float((control @ read.float()).square().mean().sqrt()),
                  "prefix_gate_rms": float((other @ read.float()).square().mean().sqrt())}


def read_margin(logits, position):
    alternatives = [i for i in range(len(logits)) if i != position]
    return logits[position] - logits[alternatives].max()


def fit_write_factor(model, adapter_layer, rows, read, action_ids, action_positions):
    failed = [row for row in rows if row["role"] == "after_failed_test"]
    verified = [row for row in rows if row["role"] == "after_passing_rerun"]
    read_states = [row for row in rows if row["role"] == "after_current_source"]
    embed = model.get_output_embeddings().weight.detach()
    read_pos = action_positions["read_file"]
    submit_pos = action_positions["submit_patch"]
    direct = (embed[action_ids[read_pos]].float() - embed[action_ids[submit_pos]].float()).cpu()
    verified_mean = torch.stack([r["writes"][-1] for r in verified]).mean(dim=0)
    directions = torch.stack((direct, torch.stack([r["writes"][-1] for r in failed]).mean(dim=0) - verified_mean,
                              torch.stack([r["writes"][-1] for r in read_states]).mean(dim=0) - verified_mean))
    basis, _ = torch.linalg.qr(torch.nn.functional.normalize(directions).T, mode="reduced")
    scale = torch.median(torch.stack([r["writes"][-1].norm() for r in failed]))
    step = CALIBRATION_FRACTION * scale
    a = read[None].to(model.device)
    derivatives = []
    probes = [*failed, *verified]
    for direction in basis.T:
        b = (step * direction).bfloat16()[:, None].to(model.device)
        response = []
        for row in probes:
            original = row["logits"]
            changed = model_logits(model, adapter_layer, row["ids"], action_ids, (a, b))
            if row["role"] == "after_failed_test":
                effect = read_margin(changed, read_pos) - read_margin(original, read_pos)
            else:
                effect = read_margin(changed, submit_pos) - read_margin(original, submit_pos)
            response.append(effect)
        derivatives.append(torch.stack(response))
    design = torch.stack(derivatives, dim=1)
    requested = torch.cat((torch.full((len(failed),), 1.5), torch.zeros(len(verified))))
    design[len(failed):] *= 2.0
    normal = design.T @ design
    coefficients = torch.linalg.solve(normal + torch.eye(len(basis.T)) * (normal.diag().mean() * 0.35 + 1e-3),
                                      design.T @ requested)
    norm_limit = MAX_WRITE_FRACTION / CALIBRATION_FRACTION
    coefficients *= min(1.0, norm_limit / float(coefficients.norm().clamp_min(1e-9)))
    write = (basis @ coefficients * step).bfloat16()
    if not torch.isfinite(write).all() or not torch.count_nonzero(write):
        raise ValueError("The finite differences supply no usable repair write")
    return write, {"measured_forward_differences": design.tolist(), "coefficients": coefficients.tolist(),
                   "write_fraction_of_fit_output": float(write.float().norm() / scale)}


def compile_arms(champion, output, read, write, champion_tensors, *, layer=LAYER):
    factors = output / f"layer{layer}_factors.safetensors"
    save_file({f"{layer}.A": read.contiguous(), f"{layer}.B": write.contiguous()}, str(factors))
    shas, deltas = {}, {}
    prefix = KEY_PREFIX_FMT.format(layer=layer)
    for arm in ARMS:
        folder = output / "adapters" / arm
        result = compile_explicit(champion, factors, folder, control=arm, seed=RANDOM_SEED, rank=1)
        shas[arm] = result["adapter_sha256"]
        reloaded = load_file(str(folder / "adapter_model.safetensors"))
        if any(not torch.equal(value, reloaded[name]) for name, value in champion_tensors.items()):
            raise ValueError("The compiled arm altered the champion")
        deltas[arm] = tuple(reloaded[f"{prefix}.lora_{key}.weight"].clone() for key in "AB")
    for candidate, random in zip(deltas["candidate"], deltas["random"], strict=True):
        if not torch.equal(candidate.flatten().abs().sort().values, random.flatten().abs().sort().values):
            raise ValueError("Random weights were not norm matched after reload")
    return shas, deltas


def screen(model, adapter_layer, rows, boundary, actions, action_ids, deltas):
    position = actions.index("read_file")
    edits = {arm: tuple(t.to(model.device) for t in values) for arm, values in deltas.items()}
    results = []
    for row in rows:
        ids = dispatch_ids(row, boundary)
        values = {arm: model_logits(model, adapter_layer, ids, action_ids, edit)
                  for arm, edit in (("champion", None), *edits.items())}
        measurements = {arm: {"best_tool": actions[int(l.argmax())], "read_margin": float(read_margin(l, position)),
                              "tool_logits": dict(zip(actions, l.tolist(), strict=True))} for arm, l in values.items()}
        result = {key: row[key] for key in ("issue", "role", "action")}
        result["measurements"] = measurements
        results.append(result)
        print(json.dumps(result), flush=True)
    return results


def gate(results):
    targets = [r for r in results if r["role"] == "after_failed_test"]
    controls = [r for r in results if r["role"] != "after_failed_test"]
    improved, flipped = [], []
    for row in targets:
        a = row["measurements"]
        if a["candidate"]["read_margin"] >= max(a[arm]["read_margin"] for arm in ("champion", "random")) + 0.125:
            improved.append(row["issue"])
        if a["candidate"]["best_tool"] == "read_file" and a["champion"]["best_tool"] != "read_file":
            flipped.append(row["issue"])
    regressions = [[r["issue"], r["role"]] for r in controls
                   if r["measurements"]["champion"]["best_tool"] != r["measurements"]["candidate"]["best_tool"]]
    return {"passed": bool(len(improved) == len(targets) == 2 and flipped and not regressions),
            "better_read_margin_than_both_controls": improved, "greedy_tool_recoveries": flipped,
            "protected_tool_changes": regressions}


@torch.inference_mode()
def run(fixture, output):
    tokenizer, tool_tokens, champion, original, replay = load_replay()
    layer = replay.lm.layers[LAYER].mlp.down_proj
    model = replay.model
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    actions = sorted(tool_tokens)
    action_ids = [tool_tokens[name] for name in actions]
    positions = {name: n for n, name in enumerate(actions)}
    fitting = rows_for(fixture["episodes"], "fit")
    validation = rows_for(fixture["episodes"], "validation") + fixture["preservation"]
    if len(fitting) != 12 or len(validation) != 14 or (
            {r["issue"] for r in fitting} & {r["issue"] for r in validation}):
        raise ValueError("Expected disjoint fitting and held-out episodes")
    observed = [harvest(model, layer, row, boundary, action_ids) for row in fitting]
    read, read_fit = fit_read_factor(observed)
    write, write_fit = fit_write_factor(model, layer, observed, read, action_ids, positions)
    shas, edits = compile_arms(champion, output, read, write, original)
    results = screen(model, layer, validation, boundary, actions, action_ids, edits)
    return {"adapter_sha256": shas, "layer": LAYER, "rank": 1, "input_columns": SPARSITY,
            "fitting_issues": sorted({r["issue"] for r in fitting}), "read_fit": read_fit, "write_fit": write_fit,
            "results": results, "heldout_gate": gate(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    packed = args.fixtures.read_bytes()
    if hashlib.sha256(packed).hexdigest() != args.sha:
        raise ValueError("Expected the pinned replay corpus")
    fixture = json.loads(gzip.decompress(packed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(fixture, args.output.parent)
    report.update(fixture_sha256=args.sha, champion_sha256=CHAMPION_SHA)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["heldout_gate"]), flush=True)


if __name__ == "__main__":
    main()
