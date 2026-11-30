"""Measure source selection and repair in full histories with one last-layer edit."""

import argparse
import gzip
import json
import math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from build_v38_feedback_replays import read_pinned
from remote_v31_measured_repair import CALL, CHAMPION_SHA, LAYER, load_replay
from remote_v44_repair_adapter import SPARSITY, compile_arms
from remote_v48_edit_adapter import CALIBRATION_FRACTION, dry_probe, protection_row, screen
from remote_v51_compound_adapter import BRANCHES, CONTROLS_SHA, CORPUS_SHA, FITTING, HELD_OUT, chunked_attention, promotion
from remote_v52_edit_adapter import INDEX_SHA as EDIT_INDEX_SHA, indexed_pairs, read_factor, solve_write


READ_INDEX_SHA = "0860a9ab4621a171d7cab6f911be8f58bc1553791e2b2f3aef6bea5db549ebf1"
PHASES = ("read", "argument")
LOGIT_BLOCK = 32
MAX_SCORE_DRIFT = 0.001


def repair_pairs(corpus, edit_index, read_index):
    if read_index["corpus_sha256"] != CORPUS_SHA or read_index["tokenizer_sha256"] != corpus["tokenizer_sha256"]:
        raise ValueError("Expected the pinned shared-prefix index")
    pairs = indexed_pairs(corpus, edit_index)
    for source, row, entry in zip(corpus["rows"], pairs, read_index["rows"], strict=True):
        if any(entry[key] != source[key] for key in ("issue", "completed_component", "snapshot")):
            raise ValueError("Read index does not match the verified repair pair")
        start = entry["shared_read_prefix_length"]
        expected = [entry[f"{arm}_next_token"] for arm in BRANCHES]
        reads = []
        for arm in BRANCHES:
            original = source[f"{arm}_continuation"]
            first = original["generated_action_spans"][0]
            if (first["action"], first["start"]) != ("read_file", 0) or not 0 < start < first["stop"]:
                raise ValueError("The two branches must start with a real read decision")
            tokens = original["tokens"][:first["stop"]]
            reads.append(tokens)
            row[arm]["phases"] = {"read": list(range(start, first["stop"])),
                                  "argument": row[arm]["argument_logit_indices"]}
        if reads[0][:start] != reads[1][:start] or [tokens[start] for tokens in reads] != expected or len(set(expected)) != 2:
            raise ValueError("The indexed choices must share the exact causal prefix")
        row["completion"]["read_choice"] = (start, expected)
        yield row


def measure(logit_blocks, sequence):
    labels = sequence["labels"]
    position, options = sequence.get("read_choice", (-1, ()))
    correct, choice, offset = [], None, 0
    for block in logit_blocks:
        logits = block.float()
        stop = offset + len(logits)
        expected = torch.as_tensor(labels[offset:stop], device=logits.device)
        correct.append((logits.gather(1, expected[:, None])[:, 0] - logits.logsumexp(dim=-1)).cpu())
        if offset <= position < stop:
            preference = logits[position - offset, options]
            choice = float(preference[0] - preference[1])
        offset = stop
    if offset != len(labels):
        raise ValueError("Expected logits at every generated action position")
    scores = torch.cat(correct)
    result = {"full": float(scores.mean()), **{key: float(scores[indices].mean())
                                              for key, indices in sequence["phases"].items()}}
    if choice is not None:
        result["shared_read_choice"] = choice
    return result


class CachedActions:
    def __init__(self, replay):
        self.replay = replay
        self.model, self.layer = replay.model, replay.layer
        self.down = self.layer.mlp.down_proj
        self.head = self.model.get_output_embeddings()
        self.cap = self.layer.config.final_logit_softcapping

    def full_forward(self, sequence, *, capture=None, edit=None):
        model, device = self.model, self.model.device
        positions = sequence["prediction_positions"]
        stock_attention = torch.nn.functional.scaled_dot_product_attention

        def save(name, value):
            capture[name] = value[:, positions].cpu()

        def save_input(_layer, args, kwargs):
            if self.layer.hidden_size_per_layer_input:
                save("pli", kwargs["per_layer_input"] if "per_layer_input" in kwargs else args[1])

        def save_down(_layer, args, output):
            save("h", args[0])
            save("raw", output)
            stop = sequence["prefill_length"] - 1
            capture["history"] = args[0][0, [*range(512, stop, 512), stop]].cpu()

        def add_edit(_layer, args, output):
            a, b = edit
            return output + (args[0] @ a.T) @ b.T

        def attention(*args, **kwargs):
            return chunked_attention(stock_attention, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.nn.functional, "scaled_dot_product_attention", attention))
            if capture is not None:
                stack.enter_context(self.layer.register_forward_pre_hook(save_input, with_kwargs=True))
                stack.enter_context(self.layer.pre_feedforward_layernorm.register_forward_pre_hook(
                    lambda _, args: save("residual", args[0])))
                stack.enter_context(self.down.register_forward_hook(save_down))
            if edit is not None:
                stack.enter_context(self.down.register_forward_hook(add_edit))
            result = model(input_ids=torch.tensor([sequence["ids"]], device=device), use_cache=False,
                           logits_to_keep=torch.tensor(positions, device=device)).logits[0]
        return measure(result.split(LOGIT_BLOCK), sequence)

    def read(self, sequence):
        states = {}
        full = self.full_forward(sequence, capture=states)
        stored = {"sequence": sequence, "states": states}
        cached = self.score(stored)
        stored["drift"] = self.verify(full, cached)
        stored["baseline"] = cached
        stored["full_baseline"] = full
        return stored

    @staticmethod
    def verify(reference, actual):
        drift = {metric: abs(value - actual[metric]) for metric, value in reference.items()
                 if metric != "shared_read_choice"}
        if any(not math.isfinite(value) or value > MAX_SCORE_DRIFT for value in drift.values()):
            raise ValueError(f"Cached final-layer mean scores differ from full forward: {drift}")
        return max(drift.values())

    def score(self, stored, edit=None):
        sequence = stored["sequence"]
        states = {key: tensor.to(self.model.device) for key, tensor in stored["states"].items() if key != "history"}
        raw = states["raw"]
        if edit is not None:
            a, b = edit
            raw = raw + (states["h"] @ a.T) @ b.T
        logits = self.head(self.replay.hidden(raw, states))[0]
        if self.cap is not None:
            logits = (logits / self.cap).tanh() * self.cap
        return measure(logits.split(LOGIT_BLOCK), sequence)


def pair_summary(complete, undo):
    return {"completion_mean_logprob": complete["full"], "undo_mean_logprob": undo["full"],
            "margin": complete["full"] - undo["full"], "read_margin": complete["read"] - undo["read"],
            "argument_margin": complete["argument"] - undo["argument"],
            "shared_read_choice": complete["shared_read_choice"]}


def scores(cache, stored, edit=None):
    return pair_summary(*(stored[arm]["baseline"] if edit is None else cache.score(stored[arm], edit) for arm in BRANCHES))


def full_scores(cache, row, edit=None):
    return pair_summary(*(cache.full_forward(row[arm], edit=edit) for arm in BRANCHES))


def fit_read(stored, controls):
    traces, norms = [], []
    for row in stored:
        extracted = {}
        for arm in BRANCHES:
            entry = row[arm]
            state, choices = entry["states"], entry["sequence"]["phases"]
            indices = choices["read"] + choices["argument"]
            norms.append(state["raw"][0, indices].float().norm(dim=-1).median())
            extracted[arm] = {"argument_activations": state["h"][0, indices].float(),
                              "activations": state["history"].float()}
        traces.append({"traces": extracted})
    read, info = read_factor(traces, controls)
    return read, info, torch.stack(norms).median()


def fit_write(cache, fitted, read, norm):
    embedding = cache.head.weight.detach()
    by_issue = {}
    for row in fitted:
        for phase in PHASES:
            means = []
            for arm in BRANCHES:
                seq = row[arm]["sequence"]
                labels = [seq["labels"][i] for i in seq["phases"][phase]]
                means.append(embedding[labels].float().mean(0).cpu())
            vector = torch.nn.functional.normalize(means[0] - means[1], dim=0)
            by_issue.setdefault((row["issue"], phase), []).append(vector)
    directions = torch.stack([torch.stack(group).mean(0) for group in by_issue.values()])
    _, strength, basis = torch.linalg.svd(directions, full_matrices=False)
    basis = basis[strength > strength.max() * 1e-5]
    if not len(basis):
        raise ValueError("Expected nonzero source selection and corrective edit directions")
    step = CALIBRATION_FRACTION * norm
    response = []
    for direction in basis:
        intervention = (read[None].to(cache.model.device), (direction * step)[:, None].bfloat16().to(cache.model.device))
        measured = [scores(cache, row, intervention) for row in fitted]
        response.append([value[key] - row["baseline"][key]
                         for key in ("read_margin", "argument_margin")
                         for value, row in zip(measured, fitted, strict=True)])
    response = torch.tensor(response).T
    factor, coeff = solve_write(response, basis, step)
    return factor, {"read_and_argument_response": response.tolist(), "coefficients": coeff.tolist(),
                    "write_fraction": float(factor.float().norm() / norm)}


def promote(targets, controls, calibration_controls):
    result = promotion(targets, controls)
    read = [r["candidate"]["read_margin"] - max(r["champion"]["read_margin"], r["random"]["read_margin"])
            for r in targets]
    changed = [r["issue"] for r in calibration_controls if r["candidate"]["winning_token"] != r["champion"]["winning_token"]]
    result["continue_to_native_replay"] &= len(read) == 2 and min(read) > 0 and not changed
    return {**result, "read_advantages_over_both_controls": read, "calibration_protected_action_changes": changed}


@torch.inference_mode()
def run(corpus, read_index, edit_index, protections, output):
    rows = list(repair_pairs(corpus, edit_index, read_index))
    split_counts = (sum(row["issue"] in FITTING for row in rows), sum(row["issue"] == HELD_OUT for row in rows))
    if len(rows) != 6 or split_counts != (4, 2):
        raise ValueError("Expected four distinct Rich pairs and two held-out Requests pairs")
    tokenizer, tools, champion, original, replay = load_replay()
    cache = CachedActions(replay)
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    fit_controls = [protection_row(row, boundary, tools) for row in protections["fitting_protection"][:2]]
    heldout_controls = [protection_row(row, boundary, tools) for row in protections["validation_protection"]]
    if (len(fit_controls), len(heldout_controls)) != (2, 6):
        raise ValueError("Expected two calibration and six held-out protection checks")
    fitting = []
    heldout = [row for row in rows if row["issue"] == HELD_OUT]
    for row in (row for row in rows if row["issue"] in FITTING):
        item = {**row, **{arm: cache.read(row[arm]) for arm in BRANCHES}}
        item["baseline"] = scores(cache, item)
        item["full_baseline"] = pair_summary(*(item[arm]["full_baseline"] for arm in BRANCHES))
        fitting.append(item)
        print(json.dumps({"issue": row["issue"], "completed_component": row["completed_component"],
                          "baseline": item["full_baseline"], "stock_cache_drift": [item[arm]["drift"] for arm in BRANCHES]}), flush=True)
    controls = [dry_probe(cache.model, cache.down, row) for row in fit_controls]
    read, read_fit, norm = fit_read(fitting, controls)
    write, write_fit = fit_write(cache, fitting, read, norm)
    shas, edits = compile_arms(champion, output, read, write, original, layer=LAYER)
    arms = {arm: tuple(value.to(cache.model.device) for value in factors) for arm, factors in edits.items()}
    edited_drift = {}
    for issue in sorted(FITTING):
        item = max((row for row in fitting if row["issue"] == issue), key=lambda row: len(row["completion"]["sequence"]["ids"]))
        branch = item["completion"]
        reference = cache.full_forward(branch["sequence"], edit=arms["candidate"])
        cached = cache.score(branch, arms["candidate"])
        edited_drift[issue] = {"mean_score_drift": cache.verify(reference, cached),
                               "first_token_margin_drift": abs(reference["shared_read_choice"] - cached["shared_read_choice"])}
    print(json.dumps({"compiled_edit_cache_score_drift": edited_drift}), flush=True)
    comparisons = {"champion": None, **arms}
    targets = [{"issue": row["issue"], "completed_component": row["completed_component"],
                **{arm: full_scores(cache, row, edit) for arm, edit in comparisons.items()}}
               for row in heldout]
    for target in targets:
        print(json.dumps(target), flush=True)
    fit_checks = screen(cache.model, cache.down, fit_controls, {"candidate": edits["candidate"]})
    preservation = screen(cache.model, cache.down, heldout_controls, edits)
    return {"corpus_sha256": CORPUS_SHA, "read_index_sha256": READ_INDEX_SHA, "edit_index_sha256": EDIT_INDEX_SHA,
            "preservation_sha256": CONTROLS_SHA, "heldout_scoring": "full_forward",
            "adapter_sha256": {"champion": CHAMPION_SHA, **shas}, "layer": LAYER, "sparse_coordinates": SPARSITY,
            "stock_cache_max_score_drift": max(row[arm]["drift"] for row in fitting for arm in BRANCHES),
            "stock_cache_max_first_token_margin_drift": max(
                abs(branch["full_baseline"]["shared_read_choice"] - branch["baseline"]["shared_read_choice"])
                for branch in (row["completion"] for row in fitting)),
            "compiled_edit_cache_score_drift": edited_drift, "read_fit": read_fit, "write_fit": write_fit,
            "fitting": [{"issue": row["issue"], "completed_component": row["completed_component"],
                         "champion": row["full_baseline"]} for row in fitting],
            "heldout": targets, "fitting_preservation": fit_checks, "preservation": preservation,
            "promotion": promote(targets, preservation, fit_checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "read-index", "edit-index", "preservation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(gzip.decompress(read_pinned(args.corpus, CORPUS_SHA)))
    read_index = json.loads(read_pinned(args.read_index, READ_INDEX_SHA))
    edit_index = json.loads(read_pinned(args.edit_index, EDIT_INDEX_SHA))
    preservation = json.loads(gzip.decompress(read_pinned(args.preservation, CONTROLS_SHA)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(corpus, read_index, edit_index, preservation, args.output.parent)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["promotion"]), flush=True)


if __name__ == "__main__":
    main()
