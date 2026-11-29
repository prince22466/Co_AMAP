"""Measure how the final global attention block affects exact source copying."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers.models.gemma4 import modeling_gemma4

from remote_v31_measured_repair import CHAMPION_SHA, LAYER, load_replay


BIAS = 2.0


def shifted_query(module, query, key, value, mask, span, amount, *, track_masses=True):
    """Compute the last attention row's change with fixed queries, keys and values."""
    if query.shape[0] != 1 or key.shape != value.shape or module.is_sliding:
        raise ValueError("Expected one unpadded replay at a global attention layer")
    key = key.repeat_interleave(module.num_key_value_groups, dim=1)
    value = value.repeat_interleave(module.num_key_value_groups, dim=1)
    if query.shape[1] != key.shape[1]:
        raise ValueError("Gemma key/value groups did not align with query heads")
    left, right = span
    if not 0 <= left < right < key.shape[-2]:
        raise ValueError("Intervention span is outside the causal context")
    scores = (query[:, :, -1:, :].float() @ key.float().transpose(-2, -1)) * module.scaling
    if mask is not None:
        row = mask[..., -1:, :scores.shape[-1]]
        scores = scores.masked_fill(~row, -torch.inf) if row.dtype == torch.bool else scores + row.float()
    before = scores.softmax(dim=-1)
    scores[..., left:right] += amount
    after = scores.softmax(dim=-1)
    change = (after - before) @ value.float()
    masses = None
    if track_masses:
        masses = [float(w[..., left:right].sum(dim=-1).mean()) for w in (before, after)]
        if not 0 <= masses[0] <= masses[1] <= 1.000001:
            raise ValueError("Positive bias did not increase attention to its window")
    return change.transpose(1, 2), masses


def observe(replay, row, span=None, amount=BIAS):
    model = replay.model
    layer = replay.layer.self_attn
    ids = torch.tensor([row["tokens"]], device=model.device)
    registry = modeling_gemma4.ALL_ATTENTION_FUNCTIONS
    get_interface = registry.get_interface
    masses = []

    def resolve(*args, **kwargs):
        native = get_interface(*args, **kwargs)

        def modified(module, query, key, value, mask, **kwargs):
            output, weights = native(module, query, key, value, mask, **kwargs)
            if module is layer and span is not None:
                if key.shape[-2] != ids.shape[-1]:
                    raise ValueError("The final attention layer has an incomplete history")
                delta, mass = shifted_query(module, query, key, value, mask, span, amount)
                output = output.clone()
                output[:, -1:] = (output[:, -1:].float() + delta).to(output.dtype)
                masses.append(mass)
            return output, weights

        return modified

    if span is None:
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    else:
        with patch.object(registry, "get_interface", new=resolve):
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    if len(masses) != int(span is not None):
        raise ValueError("Expected precisely one intervention on the final attention block")
    return logits.float(), masses[0] if masses else None


def metrics(logits, expected, alternate, masses):
    values, ids = logits.topk(3)
    return {"preferred_logit": float(logits[expected]), "comparison_logit": float(logits[alternate]),
            "preferred_minus_comparison": float(logits[expected] - logits[alternate]),
            "preferred_rank": int((logits > logits[expected]).sum()) + 1,
            "preferred_log_probability": float(logits[expected] - logits.logsumexp(dim=-1)),
            "top_tokens": ids.tolist(), "top_logits": values.tolist(), "span_attention_mass": masses}


@torch.inference_mode()
def run(fixture):
    _, _, _, _, replay = load_replay()
    attention = replay.layer.self_attn
    if attention.is_sliding or not attention.is_kv_shared_layer:
        raise ValueError("Expected layer 41 with global attention and shared keys/values")
    results = []
    for index, row in enumerate(fixture["rows"]):
        base, _ = observe(replay, row)
        if index == 0:
            zero, _ = observe(replay, row, row["source_span"], 0.0)
            if not torch.equal(zero, base):
                raise ValueError("Zero attention bias changed the model logits")
        correct, compare = row["expected"], row["alternate"]
        control = compare is None
        if control:
            compare = next(token for token in base.topk(2).indices.tolist() if token != correct)
        source, source_mass = observe(replay, row, row["source_span"])
        matched, matched_mass = observe(replay, row, row["matched_span"])
        measures = {
            "baseline": metrics(base, correct, compare, None),
            "source": metrics(source, correct, compare, source_mass),
            "matched": metrics(matched, correct, compare, matched_mass),
        }
        result = {key: value for key, value in row.items() if key != "tokens"}
        result.update(control=control, comparison_token=compare, context_tokens=len(row["tokens"]), measurements=measures)
        results.append(result)
        print(json.dumps({"issue": row["issue"], "length": len(row["tokens"]),
                          "margins": {arm: m["preferred_minus_comparison"] for arm, m in measures.items()}}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    packed = args.fixtures.read_bytes()
    if hashlib.sha256(packed).hexdigest() != args.sha:
        raise ValueError("Replay fixture hash mismatch")
    if transformers.__version__ != "5.13.1":
        raise ValueError("The attention hook requires the pinned Transformers implementation")
    fixture = json.loads(gzip.decompress(packed))
    report = {"layer_index": LAYER, "added_attention_logit": BIAS, "zero_bias_logits_identical": True,
              "fixture_sha256": args.sha, "adapter_sha256": CHAMPION_SHA, "results": run(fixture)}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
