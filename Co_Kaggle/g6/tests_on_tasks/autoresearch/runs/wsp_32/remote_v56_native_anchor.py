"""Program one rank-one adapter from the verified native repair decisions."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from build_v38_feedback_replays import read_pinned
from remote_v31_measured_repair import CALL, CHAMPION_SHA, LAYER, load_replay
from remote_v44_repair_adapter import SPARSITY, compile_arms
from remote_v48_edit_adapter import CALIBRATION_FRACTION, dry_probe, protection_row, screen
from remote_v51_compound_adapter import CONTROLS_SHA
from remote_v52_edit_adapter import read_factor, solve_write
from remote_v53_repair_path import CachedActions


PAIR_SHA = "7c8d46d5d9ddb12337d6dcbfe7a9590b8c4e13106a3aa6d2f34b4d7ed2c56b4b"
ISSUE = "rich_3675"
MIN_EFFECTS = (0.002, 0.125)


def code_positions(action, decode, delimiter):
    """Score the code lines in the archived replacement body."""
    tokens = action["action_tokens"]
    boundaries = [i for i, token in enumerate(tokens) if token == delimiter]
    previous = -1
    for opening, closing in zip(boundaries[::2], boundaries[1::2], strict=True):
        header = decode(tokens[previous + 1:opening])
        previous = closing
        if not header.endswith("new_string:"):
            continue
        body = tokens[opening + 1:closing]
        text = decode(body)
        if text != action["arguments"]["new_string"]:
            raise ValueError("The archived replacement tokens differ from the executed edit")
        ranges, offset = [], 0
        for line in text.splitlines(keepends=True):
            stripped = line.lstrip()
            if stripped and not stripped.startswith("#"):
                ranges.append((offset + len(line) - len(stripped), offset + len(line.rstrip())))
            offset += len(line)
        ends = [len(decode(body[:i])) for i in range(len(body) + 1)]
        positions = [opening + i + 1 for i, (a, b) in enumerate(zip(ends, ends[1:]))
                     if any(a < end and start < b for start, end in ranges)]
        if positions and ends[-1] == len(text) and ends == sorted(ends):
            return positions
    raise ValueError("An archived edit must contain a complete replacement body")


def action_sequence(prefix, action, decode, delimiter):
    emitted = action["action_tokens"]
    return {"ids": prefix + emitted, "prefill_length": len(prefix),
            "prediction_positions": list(range(len(prefix) - 1, len(prefix) + len(emitted) - 1)),
            "labels": emitted, "phases": {"argument": code_positions(action, decode, delimiter)}}


def sequences(pair, decode, delimiter, boundary):
    early = pair["earlier_assertion"]
    first = (early["advancing_edit"], early["non_advancing_edit"])
    if pair["issue"] != ISSUE or any(row["action"] != "edit_file" for row in first):
        raise ValueError("Expected the two applied edits from the same earlier failing source")
    passes, submits = pair["passing_edit"], pair["unchanged_submit"]
    options = (passes["action_tokens"], submits["action_tokens"])
    split = len(boundary)
    if ((passes["action"], submits["action"]) != ("edit_file", "submit_patch")
            or any(ids[:split] != boundary or len(ids) <= split for ids in options)
            or options[0][split] == options[1][split]):
        raise ValueError("Expected distinct decisions at the shared failed-test tool boundary")
    prefix = pair["tokens"] + boundary
    edit, submit = (ids[split] for ids in options)
    end = {"ids": prefix, "prefill_length": len(prefix), "prediction_positions": [len(prefix) - 1],
           "labels": [edit], "phases": {"argument": [0]}, "read_choice": (0, [edit, submit])}
    return tuple(action_sequence(early["tokens"], row, decode, delimiter) for row in first) + (end,)


def fit_read(cached, protection):
    traces, norms = [], []
    for row in cached:
        state = row["states"]
        indices = row["sequence"]["phases"]["argument"]
        norms.append(state["raw"][0, indices].float().norm(dim=-1).median())
        traces.append({"activations": state["history"].float(),
                       "argument_activations": state["h"][0, indices].float()})
    groups = ({"traces": {"completion": traces[0], "undo": traces[1]}},
              {"traces": {"completion": traces[2], "undo": traces[2]}})
    read, info = read_factor(groups, protection)
    return read, info, torch.stack(norms).median()


def margins(earlier_positive, earlier_negative, end):
    return {"code_margin": earlier_positive["argument"] - earlier_negative["argument"],
            "full_edit_margin": earlier_positive["full"] - earlier_negative["full"],
            "edit_vs_submit": end["shared_read_choice"]}


def normalized_basis(cache, contexts):
    embeddings = cache.head.weight.detach()
    mean = []
    for seq in contexts[:2]:
        labels = [seq["labels"][i] for i in seq["phases"]["argument"]]
        mean.append(embeddings[labels].float().mean(0).cpu())
    _, (edit, submit) = contexts[-1]["read_choice"]
    proposed = torch.stack((mean[0] - mean[1], (embeddings[edit].float() - embeddings[submit].float()).cpu()))
    proposed = torch.nn.functional.normalize(proposed)
    _, values, vectors = torch.linalg.svd(proposed, full_matrices=False)
    basis = vectors[values > values.max() * 1e-5]
    if not len(basis):
        raise ValueError("Observed edit and submission choices supplied no write directions")
    return basis


def fit_write(cache, contexts, cached, read, norm):
    basis = normalized_basis(cache, contexts)
    base = margins(*(row["baseline"] for row in cached))
    step = CALIBRATION_FRACTION * norm
    measures = ("code_margin", "edit_vs_submit")
    response = []
    for direction in basis:
        pair = (read[None].to(cache.model.device), (direction * step)[:, None].bfloat16().to(cache.model.device))
        edited = margins(*(cache.score(row, pair) for row in cached[:2]),
                         cache.full_forward(contexts[-1], edit=pair))
        response.append([edited[key] - base[key] for key in measures])
    response = torch.tensor(response).T
    scaled = response * (0.04 / torch.tensor([0.02, 0.5]))[:, None]
    write, coeff = solve_write(scaled, basis, step)
    return write, {"measures": list(measures), "response": response.tolist(), "coefficients": coeff.tolist(),
                   "write_fraction": float(write.float().norm() / norm)}


def promotion(measured, controls):
    candidate, champion, random = (measured[arm] for arm in ("candidate", "champion", "random"))
    names = ("code_margin", "edit_vs_submit")
    advantage = {name: candidate[name] - max(champion[name], random[name]) for name in names}
    changed = [row["issue"] for row in controls if row["candidate"]["winning_token"] != row["champion"]["winning_token"]]
    passes = all(advantage[name] >= floor for name, floor in zip(names, MIN_EFFECTS, strict=True))
    return {"continue_to_native_replay": passes and not changed,
            "observed_anchor_advantage_over_both_controls": advantage, "protected_action_changes": changed}


@torch.inference_mode()
def run(anchor, protections, output):
    tokenizer, tools, champion, original, replay = load_replay()
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    delimiter = tokenizer.convert_tokens_to_ids('<|"|>')

    def decode(tokens):
        return tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    contexts = sequences(anchor, decode, delimiter, boundary)
    cache = CachedActions(replay)
    fit = [protection_row(row, boundary, tools) for row in protections["fitting_protection"][:2]]
    validation = [protection_row(row, boundary, tools) for row in protections["validation_protection"]]
    if (len(fit), len(validation)) != (2, 6) or any(row["issue"] == ISSUE for row in fit + validation):
        raise ValueError("Expected disjoint fit and validation protection cases")
    print("Capturing the two observed repair decisions and matching full-forward scores.", flush=True)
    cached = [cache.read(context) for context in contexts[:2]]
    dispatch = {"sequence": contexts[-1], "states": {}}
    dispatch["baseline"] = cache.full_forward(contexts[-1], capture=dispatch["states"])
    cached.append(dispatch)
    examples = [dry_probe(cache.model, cache.down, row) for row in fit]
    read, info, norm = fit_read(cached, examples)
    write, directions = fit_write(cache, contexts, cached, read, norm)
    shas, arms = compile_arms(champion, output, read, write, original, layer=LAYER)
    device_arms = {"champion": None, **{arm: tuple(x.to(cache.model.device) for x in pair) for arm, pair in arms.items()}}
    measured = {arm: margins(*(cache.full_forward(row, edit=pair) for row in contexts))
                for arm, pair in device_arms.items()}
    print(json.dumps(measured), flush=True)
    controls = screen(cache.model, cache.down, fit + validation, arms)
    return {"pair_sha256": PAIR_SHA, "preservation_sha256": CONTROLS_SHA, "adaptation_issue": ISSUE,
            "adapter_sha256": {"champion": CHAMPION_SHA, **shas}, "layer": LAYER, "sparse_coordinates": SPARSITY,
            "prefix_lengths": [ctx["prefill_length"] for ctx in contexts],
            "direct_training_positions": [len(ctx["phases"]["argument"]) for ctx in contexts],
            "cache_calibration_max_mean_drift": max(row["drift"] for row in cached[:2]),
            "read_fit": info, "write_fit": directions, "full_forward_anchors": measured,
            "protection": controls, "promotion": promotion(measured, controls)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pair", "preservation", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    pair = json.loads(gzip.decompress(read_pinned(args.pair, PAIR_SHA)))
    protection = json.loads(gzip.decompress(read_pinned(args.preservation, CONTROLS_SHA)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = run(pair, protection, args.output.parent)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["promotion"]), flush=True)


if __name__ == "__main__":
    main()
