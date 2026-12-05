"""Calibrate a sparse adapter at the edit arguments in verified repair pairs."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from build_v38_feedback_replays import read_pinned
from remote_v31_measured_repair import CALL, CHAMPION_SHA, load_replay
from remote_v44_repair_adapter import LAYER, SPARSITY, compile_arms
from remote_v48_edit_adapter import CALIBRATION_FRACTION, MAX_WRITE_FRACTION, dry_probe, protection_row, screen
from remote_v51_compound_adapter import BRANCHES, CONTROLS_SHA, CORPUS_SHA, FITTING, HELD_OUT, pair, promotion, score_sequence


INDEX_SHA = "1c8141317e520d2a537607dbc299a9a7a2466a0f51f955bfdb457c4e6ae803fd"


def indexed_pairs(corpus, index):
    if index["corpus_sha256"] != CORPUS_SHA or index["tokenizer_sha256"] != corpus["tokenizer_sha256"]:
        raise ValueError("The edit index must use the pinned repair corpus and tokenizer")
    for source, entry in zip(corpus["rows"], index["rows"], strict=True):
        if any(entry[key] != source[key] for key in ("issue", "completed_component", "snapshot")):
            raise ValueError("Edit index snapshot and repair component must match the verified pair")
        row = pair(source)
        for branch in BRANCHES:
            sequence = row[branch]
            offsets = {offset for field in entry["continuation_offsets"].values() for offset in field[branch]}
            edit, = [span for span in source[f"{branch}_continuation"]["generated_action_spans"]
                     if span["action"] == "edit_file"]
            if not offsets or any(not edit["start"] <= offset < edit["stop"] for offset in offsets):
                raise ValueError("Every indexed token must belong to the generated edit action")
            actual = {sequence["prefill_length"] + offset - 1 for offset in offsets}
            indices = [i for i, position in enumerate(sequence["prediction_positions"]) if position in actual]
            if len(indices) != len(actual):
                raise ValueError("Could not map the indexed edit tokens to model prediction positions")
            sequence["argument_logit_indices"] = indices
        yield row


def score_pair(model, layer, row, update=None, collect=False):
    full, arguments, traces = {}, {}, {}
    for branch in BRANCHES:
        full[branch], traces[branch] = score_sequence(model, layer, row[branch], update, collect)
        arguments[branch] = traces[branch]["argument_mean_logprob"]
    result = {"completion_mean_logprob": full["completion"], "undo_mean_logprob": full["undo"],
              "argument_logprobs": arguments, "margin": full["completion"] - full["undo"],
              "argument_margin": arguments["completion"] - arguments["undo"]}
    if collect:
        result["traces"] = traces
    return result


def balanced(groups):
    return torch.cat([group / (len(group) * len(groups)) ** 0.5 for group in groups])


def read_factor(fitting, protected):
    traces = [row["traces"][branch] for row in fitting for branch in BRANCHES]
    targets = [trace["argument_activations"] for trace in traces]
    history = [trace["activations"] for trace in traces]
    controls = [row["activations"][-1:] for row in protected]
    positive = balanced(targets)
    negative = torch.cat((balanced(history), balanced(controls)))
    mean = torch.stack([group.mean(0) for group in targets]).mean(0)
    baseline = torch.stack([group.mean(0) for group in history + controls]).mean(0)
    energy = positive.square().sum(0) + negative.square().sum(0)
    support = (mean * (mean - baseline) / energy.clamp_min(1e-9)).topk(SPARSITY).indices
    target, background = positive[:, support], negative[:, support]
    gram = target.T @ target + background.T @ background
    ridge = torch.eye(len(support)) * gram.diag().mean().clamp_min(1e-9) * 0.3
    response = sum(group[:, support].mean(0) for group in targets) / len(targets)
    factor = torch.zeros_like(mean)
    factor[support] = torch.linalg.solve(gram + ridge, response)
    peak = (torch.cat(targets) @ factor).abs().max()
    factor = (factor / peak.clamp_min(1.0)).bfloat16()
    if not torch.isfinite(factor).all() or not torch.count_nonzero(factor):
        raise ValueError("The argument positions did not produce a usable read factor")
    rounded = factor.float()
    history_signal = torch.cat(history) @ rounded
    return factor, {"mean_argument_signal": [float((group @ rounded).mean()) for group in targets],
                    "history_signal_rms": float(history_signal.square().mean().sqrt()),
                    "protected_signal": (torch.cat(controls) @ rounded).tolist()}


def write_basis(model, fitting):
    embedding = model.get_output_embeddings().weight.detach()
    by_issue = {}
    for row in fitting:
        means = {}
        for branch in BRANCHES:
            sequence = row[branch]
            labels = [sequence["labels"][i] for i in sequence["argument_logit_indices"]]
            means[branch] = embedding[labels].float().mean(0).cpu()
        diff = means["completion"] - means["undo"]
        by_issue.setdefault(row["issue"], []).append(torch.nn.functional.normalize(diff, dim=0))
    directions = torch.stack([torch.stack(group).mean(0) for group in by_issue.values()])
    _, values, vectors = torch.linalg.svd(directions, full_matrices=False)
    basis = vectors[values > values.max() * 1e-5]
    if not len(basis):
        raise ValueError("The changed argument tokens supplied no write directions")
    return basis


def solve_write(response, basis, step):
    gram = response.T @ response
    ridge = torch.eye(len(basis)) * gram.diag().mean().clamp_min(1e-8) * 0.35
    desired = torch.full((len(response),), 0.04)
    coefficients = torch.linalg.solve(gram + ridge, response.T @ desired)
    limit = MAX_WRITE_FRACTION / CALIBRATION_FRACTION
    coefficients *= limit / coefficients.norm().clamp_min(limit)
    factor = (coefficients @ basis * step).bfloat16()
    if not torch.isfinite(factor).all() or not torch.count_nonzero(factor):
        raise ValueError("The measured argument response supplied no usable write")
    return factor, coefficients


def write_factor(model, layer, fitting, read):
    basis = write_basis(model, fitting)
    raw_norms = [trace["argument_write_norm"] for row in fitting for trace in row["traces"].values()]
    norm = torch.stack(raw_norms).median()
    step = CALIBRATION_FRACTION * norm
    target_changes, full_changes = [], []
    for direction in basis:
        update = (read[None].to(model.device), (direction * step)[:, None].bfloat16().to(model.device))
        scores = [score_pair(model, layer, row, update) for row in fitting]
        target_changes.append([score["argument_margin"] - row["argument_margin"]
                               for score, row in zip(scores, fitting, strict=True)])
        full_changes.append([score["margin"] - row["margin"] for score, row in zip(scores, fitting, strict=True)])
        print(json.dumps({"argument_changes": target_changes[-1], "full_action_changes": full_changes[-1]}), flush=True)
    response = torch.tensor(target_changes).T
    factor, coefficients = solve_write(response, basis, step)
    return factor, {"argument_response": response.tolist(), "full_action_response": torch.tensor(full_changes).T.tolist(),
                    "coefficients": coefficients.tolist(), "write_fraction": float(factor.float().norm() / norm)}


def promotion_screen(targets, controls, fitting_controls):
    decision = promotion(targets, controls)
    advantages = [row["candidate"]["argument_margin"] - max(row["champion"]["argument_margin"],
                                                            row["random"]["argument_margin"]) for row in targets]
    fitting_changes = [r["issue"] for r in fitting_controls
                       if r["candidate"]["winning_token"] != r["champion"]["winning_token"]]
    decision["continue_to_native_replay"] &= len(advantages) == 2 and min(advantages) > 0 and not fitting_changes
    return {**decision, "argument_advantages_over_both_controls": advantages,
            "fitting_protected_action_changes": fitting_changes}


@torch.inference_mode()
def run(corpus, index, protections, output):
    rows = list(indexed_pairs(corpus, index))
    fitting = [row for row in rows if row["issue"] in FITTING]
    heldout = [row for row in rows if row["issue"] == HELD_OUT]
    if (len(rows), len(fitting), len(heldout)) != (6, 4, 2):
        raise ValueError("Expected four Rich fitting pairs and two held-out Requests pairs")
    tokenizer, tools, champion, original, replay = load_replay()
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    model, layer = replay.model, replay.lm.layers[LAYER].mlp.down_proj
    fit_controls = [protection_row(row, boundary, tools) for row in protections["fitting_protection"][:2]]
    heldout_controls = [protection_row(row, boundary, tools) for row in protections["validation_protection"]]
    if (len(fit_controls), len(heldout_controls)) != (2, 6):
        raise ValueError("Expected separate calibration and preservation controls")
    print("Measuring indexed edit arguments in the full champion histories.", flush=True)
    fitting = [{**row, **score_pair(model, layer, row, collect=True)} for row in fitting]
    protected = [dry_probe(model, layer, row) for row in fit_controls]
    read, read_info = read_factor(fitting, protected)
    print(json.dumps({"read_fit": read_info}), flush=True)
    write, write_info = write_factor(model, layer, fitting, read)
    shas, edits = compile_arms(champion, output, read, write, original)
    arms = {"champion": None, **{arm: tuple(x.to(model.device) for x in values) for arm, values in edits.items()}}
    fit_checks = screen(model, layer, fit_controls, {"candidate": edits["candidate"]})
    targets = []
    for row in heldout:
        measured = {arm: score_pair(model, layer, row, update) for arm, update in arms.items()}
        result = {"issue": row["issue"], "completed_component": row["completed_component"], **measured}
        print(json.dumps(result), flush=True)
        targets.append(result)
    controls = screen(model, layer, heldout_controls, edits)
    return {"corpus_sha256": CORPUS_SHA, "index_sha256": INDEX_SHA, "preservation_sha256": CONTROLS_SHA,
            "adapter_sha256": {"champion": CHAMPION_SHA, **shas}, "layer": LAYER, "sparse_coordinates": SPARSITY,
            "fitting_cases": [{key: row[key] for key in ("issue", "completed_component", "argument_margin", "margin")}
                              for row in fitting], "read_fit": read_info, "write_fit": write_info, "heldout": targets,
            "fitting_preservation": fit_checks, "preservation": controls,
            "promotion": promotion_screen(targets, controls, fit_checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "index", "preservation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(gzip.decompress(read_pinned(args.corpus, CORPUS_SHA)))
    index = json.loads(read_pinned(args.index, INDEX_SHA))
    preservation = json.loads(gzip.decompress(read_pinned(args.preservation, CONTROLS_SHA)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(corpus, index, preservation, args.output.parent)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["promotion"]), flush=True)


if __name__ == "__main__":
    main()
