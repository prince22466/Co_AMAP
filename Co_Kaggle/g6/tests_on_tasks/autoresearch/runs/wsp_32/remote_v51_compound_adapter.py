"""Fit a sparse intervention to measured likelihoods of complete repair actions."""

import argparse
import gzip
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from build_v38_feedback_replays import read_pinned
from remote_v31_measured_repair import CALL, CHAMPION_SHA, load_replay
from remote_v44_repair_adapter import LAYER, SPARSITY, compile_arms
from remote_v48_edit_adapter import (
    CALIBRATION_FRACTION, MAX_WRITE_FRACTION, dry_probe, protection_row, read_factor, screen,
)


CORPUS_SHA = "1a7fcedf0aa63d370b414a0a00c66c1dcd1923b893b724a987c0ad516f953cc9"
CONTROLS_SHA = "ba11721fb0dcc46236cd03dbf712e8046e59597c0113b52531d9ecb042e4f9c7"
FITTING = {"rich_3130", "rich_3296"}
HELD_OUT = "requests_6589"
BRANCHES = ("completion", "undo")
ATTENTION_CHUNK = 768


def chunked_attention(original, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
                      *, scale=None, enable_gqa=False):
    """Bound the SDPA workspace while keeping the full key and value sequence."""
    length = query.shape[-2]
    if length <= ATTENTION_CHUNK:
        return original(query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)
    if dropout_p or (is_causal and attn_mask is not None):
        raise ValueError("Expected inference attention with a single mask")
    pieces = []
    keys = torch.arange(key.shape[-2], device=query.device) if is_causal else None
    for start in range(0, length, ATTENTION_CHUNK):
        end = min(start + ATTENTION_CHUNK, length)
        mask = attn_mask
        if is_causal:
            positions = torch.arange(start, end, device=query.device)
            mask = keys[None, :] <= positions[:, None]
        elif mask is not None and mask.shape[-2] != 1:
            mask = mask[..., start:end, :]
        pieces.append(original(query[..., start:end, :], key, value, mask, 0.0, False,
                               scale=scale, enable_gqa=enable_gqa))
    return torch.cat(pieces, dim=-2)


def branch_data(row, branch):
    prefix = row["post_failure_tokens"]
    suffix = row[f"{branch}_continuation"]
    ids = prefix + suffix["tokens"]
    spans = suffix["generated_action_spans"]
    positions = [len(prefix) + i for span in spans for i in range(span["start"], span["stop"])]
    if not positions or positions != sorted(set(positions)) or not 0 < positions[0] <= positions[-1] < len(ids):
        raise ValueError("Expected complete, non-overlapping generated action spans")
    return {"ids": ids[:positions[-1] + 1], "prediction_positions": [i - 1 for i in positions],
            "labels": [ids[i] for i in positions], "prefill_length": len(prefix)}


def score_sequence(model, layer, branch, update=None, collect=False):
    captured = {}
    indexed = branch.get("argument_logit_indices")

    def read_gate(_layer, args, output):
        position = branch["prefill_length"] - 1
        positions = [*range(512, position, 512), position]
        captured["activations"] = args[0][0, positions].float().cpu()
        captured["write_norm"] = output[0, position].float().norm().cpu()
        if indexed is not None:
            prediction_positions = branch["prediction_positions"]
            relevant = [prediction_positions[i] for i in indexed]
            captured["argument_activations"] = args[0][0, relevant].float().cpu()
            captured["argument_write_norm"] = output[0, relevant].float().norm(dim=-1).median().cpu()

    def apply_gate(_layer, args, output):
        a, b = update
        return output + (args[0] @ a.T) @ b.T

    if update is not None and collect:
        raise ValueError("Fit activation traces must use the frozen champion")
    hook = (layer.register_forward_hook(read_gate) if collect else
            layer.register_forward_hook(apply_gate) if update is not None else nullcontext())
    positions = torch.tensor(branch["prediction_positions"], device=model.device)
    tokens = torch.tensor([branch["ids"]], device=model.device)
    labels = torch.tensor(branch["labels"], device=model.device)
    native_attention = torch.nn.functional.scaled_dot_product_attention
    def attention(*args, **kwargs):
        return chunked_attention(native_attention, *args, **kwargs)

    with hook, patch.object(torch.nn.functional, "scaled_dot_product_attention", new=attention):
        logits = model(input_ids=tokens, logits_to_keep=positions, use_cache=False).logits[0]
    if len(logits) != len(labels):
        raise ValueError("The model did not select the requested action positions")
    scores = []
    for block, expected in zip(logits.split(16), labels.split(16), strict=True):
        logit = block.float()
        scores.append(logit.gather(1, expected[:, None])[:, 0] - torch.logsumexp(logit, dim=-1))
    scores = torch.cat(scores)
    if indexed is not None:
        captured["argument_mean_logprob"] = float(scores[indexed].mean())
    return float(scores.mean()), captured


def score_pair(model, layer, row, update=None, collect=False):
    complete, captured = score_sequence(model, layer, row["completion"], update, collect)
    undo, _ = score_sequence(model, layer, row["undo"], update)
    return {"completion_mean_logprob": complete, "undo_mean_logprob": undo, "margin": complete - undo, **captured}


def pair(row):
    return {"issue": row["issue"], "completed_component": row["completed_component"],
            **{branch: branch_data(row, branch) for branch in BRANCHES}}


def write_factor(model, layer, fitting, controls, read):
    embeddings = model.get_output_embeddings().weight.detach()
    directions = {}
    for row in fitting:
        positive = embeddings[row["completion"]["labels"]].float().mean(0)
        negative = embeddings[row["undo"]["labels"]].float().mean(0)
        directions.setdefault(row["issue"], []).append(torch.nn.functional.normalize(positive - negative, dim=0).cpu())
    proposed = torch.stack([torch.stack(d).mean(0) for d in directions.values()])
    _, singular, basis = torch.linalg.svd(proposed, full_matrices=False)
    basis = basis[singular > singular.max() * 1e-5]
    if len(basis) == 0:
        raise ValueError("Complete and undo action tokens supplied no write directions")
    reference_norm = torch.stack([r["write_norm"] for r in fitting]).median()
    step = CALIBRATION_FRACTION * reference_norm
    emissions = []
    for direction in basis:
        update = (read[None].to(model.device), (direction * step)[:, None].bfloat16().to(model.device))
        effects = [score_pair(model, layer, row, update)["margin"] - row["margin"] for row in fitting]
        control_scores = screen(model, layer, controls, {"candidate": update})
        effects.extend(row["candidate"]["expected_margin"] - row["champion"]["expected_margin"]
                       for row in control_scores)
        emissions.append(effects)
    response = torch.tensor(emissions).T
    weighted = response.clone()
    weighted[len(fitting):] *= 0.5
    desired = torch.tensor([0.04] * len(fitting) + [0.0] * len(controls))
    gram = weighted.T @ weighted
    ridge = torch.eye(len(basis)) * (0.35 * gram.diag().mean() + 1e-5)
    coefficients = torch.linalg.solve(gram + ridge, weighted.T @ desired)
    limit = MAX_WRITE_FRACTION / CALIBRATION_FRACTION
    coefficients *= min(1.0, limit / float(coefficients.norm().clamp_min(1e-9)))
    factor = ((coefficients @ basis) * step).bfloat16()
    if not torch.isfinite(factor).all() or not torch.count_nonzero(factor):
        raise ValueError("Finite calibration did not produce a usable write factor")
    return factor, {"observed_margin_response": response.tolist(), "coefficients": coefficients.tolist(),
                    "write_fraction": float(factor.float().norm() / reference_norm)}


def promotion(targets, controls):
    changed = [r["issue"] for r in controls if r["candidate"]["winning_token"] != r["champion"]["winning_token"]]
    improvements = [r["candidate"]["margin"] - max(r["champion"]["margin"], r["random"]["margin"]) for r in targets]
    return {"continue_to_native_replay": len(improvements) == 2 and min(improvements) > 0
            and sum(improvements) / len(improvements) >= 0.01 and not changed,
            "advantages_over_both_controls": improvements, "protected_action_token_changes": changed}


@torch.inference_mode()
def run(corpus, protections, output):
    fitting = [pair(row) for row in corpus["rows"] if row["issue"] in FITTING]
    heldout = [pair(row) for row in corpus["rows"] if row["issue"] == HELD_OUT]
    if (len(fitting), len(heldout)) != (4, 2):
        raise ValueError("Expected four Rich fitting pairs and two held-out Requests pairs")
    tokenizer, tools, champion, original, replay = load_replay()
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    model = replay.model
    layer = replay.lm.layers[LAYER].mlp.down_proj
    fitting_controls = [protection_row(row, boundary, tools) for row in protections["fitting_protection"][:2]]
    heldout_controls = [protection_row(row, boundary, tools) for row in protections["validation_protection"]]
    if (len(fitting_controls), len(heldout_controls)) != (2, 6):
        raise ValueError("Expected the existing separate preservation controls")
    print("Measuring full-action margins on fitting snapshots.", flush=True)
    fit = [{**row, **score_pair(model, layer, row, collect=True)} for row in fitting]
    protected = [dry_probe(model, layer, row) for row in fitting_controls]
    read, read_info = read_factor(fit, protected)
    write, write_info = write_factor(model, layer, fit, fitting_controls, read)
    shas, edits = compile_arms(champion, output, read, write, original)
    arms = {"champion": None, **{arm: tuple(x.to(model.device) for x in values) for arm, values in edits.items()}}
    targets = []
    for row in heldout:
        measured = {arm: score_pair(model, layer, row, update) for arm, update in arms.items()}
        result = {"issue": row["issue"], "completed_component": row["completed_component"], **measured}
        print(json.dumps(result), flush=True)
        targets.append(result)
    controls = screen(model, layer, heldout_controls, edits)
    return {"corpus_sha256": CORPUS_SHA, "preservation_sha256": CONTROLS_SHA,
            "adapter_sha256": {"champion": CHAMPION_SHA, **shas}, "layer": LAYER, "sparse_coordinates": SPARSITY,
            "fitting_cases": [{"issue": r["issue"], "completed_component": r["completed_component"],
                               "champion_margin": r["margin"]} for r in fit],
            "read_fit": read_info, "write_fit": write_info, "heldout": targets,
            "preservation": controls, "promotion": promotion(targets, controls)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "preservation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(gzip.decompress(read_pinned(args.corpus, CORPUS_SHA)))
    preservation = json.loads(gzip.decompress(read_pinned(args.preservation, CONTROLS_SHA)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(corpus, preservation, args.output.parent)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["promotion"]), flush=True)


if __name__ == "__main__":
    main()
