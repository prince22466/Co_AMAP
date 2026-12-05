"""Program one sparse, rank-one query adapter from the V40 attention contrast."""

import argparse
import gzip
import hashlib
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers.models.gemma4 import modeling_gemma4

from remote_v31_measured_repair import CHAMPION_SHA, LAYER, load_replay
from remote_v40_source_attention import BIAS, metrics


SPARSITY = 128
QUERY_FRACTION = 0.10
RIDGE = 1.0
SEED = 41


def attention_direction(module, query, key, mask, source_span, raw, rotation):
    """Express the V40 change in attention as a contrast of the original keys."""
    keys = key[0].float().repeat_interleave(module.num_key_value_groups, dim=0)
    if keys.shape[0] != query.shape[1]:
        raise ValueError("Unexpected number of global attention heads")
    scores = (keys @ query[0, :, -1, :, None].float()).squeeze(-1) * module.scaling
    if mask is not None:
        causal = mask[0, ..., -1, :keys.shape[-2]]
        scores = scores.masked_fill(~causal, -torch.inf) if causal.dtype == torch.bool else scores + causal.float()
    before = scores.softmax(dim=-1)
    left, right = source_span
    scores[:, left:right] += BIAS
    after = scores.softmax(dim=-1)
    contrast = torch.einsum("hs,hsd->hd", after - before, keys)
    cos, sin = rotation
    unrotated = contrast * cos - modeling_gemma4.rotate_half(contrast * sin)
    normed = unrotated * module.q_norm.weight.float()
    raw = raw.reshape_as(normed)
    square = raw.square().mean(-1, keepdim=True) + module.q_norm.eps
    tangent = (normed - raw * (normed * raw).mean(-1, keepdim=True) / square) / square.sqrt()
    return tangent.flatten()


def harvest(replay, row):
    layer = replay.layer.self_attn
    is_target = row["alternate"] is not None
    tokens = torch.tensor([row["tokens"]], device=replay.model.device)
    positions = list(range(384, tokens.shape[-1] - 128, 768))
    saved = {}

    def projection(_module, args, output):
        saved["h"] = args[0][0, -1].float()
        saved["background"] = args[0][0, positions].float()
        saved["q"] = output[0, -1].float()

    def capture_rotation(_module, _args, kwargs):
        cos, sin = kwargs["position_embeddings"]
        saved["rotation"] = (cos[0, -1].float(), sin[0, -1].float())

    registry = modeling_gemma4.ALL_ATTENTION_FUNCTIONS
    get_interface = registry.get_interface

    def resolve(*args, **kwargs):
        native = get_interface(*args, **kwargs)

        def observed(module, query, key, value, mask, **kwargs):
            if module is layer and is_target:
                if key.shape[-2] != tokens.shape[-1]:
                    raise ValueError("Expected a full key history for the final text layer")
                saved["direction"] = attention_direction(
                    module, query, key, mask, row["source_span"], saved["q"], saved["rotation"]
                )
            return native(module, query, key, value, mask, **kwargs)

        return observed

    with layer.q_proj.register_forward_hook(projection), layer.register_forward_pre_hook(
            capture_rotation, with_kwargs=True), patch.object(registry, "get_interface", new=resolve):
        replay.model(input_ids=tokens, use_cache=False, logits_to_keep=1)
    if ("direction" in saved) != is_target:
        raise ValueError("Expected one key contrast on each fitting target")
    del saved["rotation"]
    return {name: value.cpu() for name, value in saved.items()}


def fit_factors(rows):
    targets = [row for row in rows if "direction" in row]
    contrast = torch.nn.functional.normalize(torch.stack([r["direction"] for r in targets]))
    _, singular, directions = torch.linalg.svd(contrast, full_matrices=False)
    write = directions[0]
    alignment = contrast @ write
    desired = alignment / alignment.abs().max()

    target_inputs = torch.stack([r["h"] for r in targets])
    background = torch.cat([r["background"] for r in rows])
    control_inputs = torch.stack([r["h"] for r in rows if "direction" not in r])
    # Each background group contributes the same total squared error as the fitting targets.
    inputs = torch.cat([target_inputs, background * (len(targets) / len(background)) ** 0.5,
                        control_inputs * len(targets) ** 0.5])
    objectives = torch.cat([desired, torch.zeros(len(inputs) - len(targets))])
    support = (inputs.T @ objectives).abs().topk(SPARSITY).indices
    design = inputs[:, support]
    gram = design.T @ design
    coefficients = torch.linalg.solve(gram + torch.eye(len(support)) * gram.diag().mean() * RIDGE,
                                      design.T @ objectives)
    read = torch.zeros(inputs.shape[-1])
    read[support] = coefficients
    q_norm = torch.stack([r["q"].norm() for r in targets])
    scale = QUERY_FRACTION * q_norm.median()
    write = write * scale
    candidate = read.to(torch.bfloat16), write.to(torch.bfloat16)
    if not all(torch.isfinite(v).all() and torch.count_nonzero(v) for v in candidate):
        raise ValueError("The sparse rank-one solve produced invalid factors")
    generator = torch.Generator().manual_seed(SEED)
    random = (candidate[0][torch.randperm(len(read), generator=generator)],
              candidate[1][torch.randperm(len(write), generator=generator)]
              * (2 * torch.randint(2, (len(write),), generator=generator) - 1))
    diagnostics = {
        "fit_direction_singular_values": singular.tolist(),
        "fit_direction_alignments": alignment.tolist(),
        "fit_query_edit_fraction": ((target_inputs @ read).abs() * write.norm() / q_norm).tolist(),
        "background_gate_rms": float((background @ read).square().mean().sqrt()),
        "successful_control_gate": (control_inputs @ read).tolist(),
    }
    return candidate, random, diagnostics


def save_adapter(directory, champion, champion_tensors, factors):
    directory.mkdir(parents=True, exist_ok=False)
    prefix = f"base_model.model.model.language_model.layers.{LAYER}.self_attn.q_proj"
    tensors = dict(champion_tensors)
    tensors.update({prefix + ".lora_A.weight": factors[0][None, :],
                    prefix + ".lora_B.weight": factors[1][:, None]})
    with zipfile.ZipFile(champion) as archive:
        config = json.loads(archive.read("adapters/wsp_r1/adapter_config.json"))
    if config["r"] != 1 or config["lora_alpha"] != 1 or config["target_modules"] != ["down_proj"]:
        raise ValueError("Expected the original rank-one champion adapter")
    config["target_modules"] = ["down_proj", "q_proj"]
    config["layers_to_transform"] = sorted(config["layers_to_transform"] + [LAYER])
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    weights = directory / "adapter_model.safetensors"
    save_file(tensors, str(weights))
    restored = load_file(str(weights))
    if tensors.keys() != restored.keys() or any(not torch.equal(v, restored[k]) for k, v in tensors.items()):
        raise ValueError("The programmed weights failed the safetensors round-trip")
    return hashlib.sha256(weights.read_bytes()).hexdigest()


def saved_factors(directory):
    weights = load_file(str(directory / "adapter_model.safetensors"))
    a, = [v for k, v in weights.items() if k.endswith(".q_proj.lora_A.weight")]
    b, = [v for k, v in weights.items() if k.endswith(".q_proj.lora_B.weight")]
    return a, b


def observe(replay, tokens, factors=None):
    model = replay.model
    ids = torch.tensor([tokens], device=model.device)

    def predict():
        return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    if factors is None:
        return predict()
    a, b = (v.to(model.device) for v in factors)

    def add(_module, inputs, output):
        return output + (inputs[0] @ a.T) @ b.T

    with replay.layer.self_attn.q_proj.register_forward_hook(add):
        return predict()


def screen(replay, validation, candidate, random):
    results = []
    for row in validation:
        base = observe(replay, row["tokens"])
        preferred = row["expected"]
        alternate = row["alternate"]
        control = alternate is None
        if control:
            alternate = next(token for token in base.topk(2).indices.tolist() if token != preferred)
        measurements = {
            "champion": metrics(base, preferred, alternate, None),
            "candidate": metrics(observe(replay, row["tokens"], candidate), preferred, alternate, None),
            "random": metrics(observe(replay, row["tokens"], random), preferred, alternate, None),
        }
        result = {"issue": row["issue"], "control": control, "preferred": preferred,
                  "alternate": alternate, "measurements": measurements}
        results.append(result)
        print(json.dumps({"issue": row["issue"], "control": control, "margins": {
            name: value["preferred_minus_comparison"] for name, value in measurements.items()}}), flush=True)
    return results


def assesses(results):
    filter_targets = [row for row in results if not row["control"]]
    controls = [row for row in results if row["control"]]
    beats_both = []
    recovered = []
    lost = []
    for row in filter_targets:
        metrics_by_arm = row["measurements"]
        candidate = metrics_by_arm["candidate"]
        if candidate["preferred_minus_comparison"] >= max(
                metrics_by_arm[arm]["preferred_minus_comparison"] for arm in ("champion", "random")) + 0.125:
            beats_both.append(row["issue"])
        if (candidate["top_tokens"][0] == row["preferred"]
                and metrics_by_arm["champion"]["top_tokens"][0] != row["preferred"]
                and metrics_by_arm["random"]["top_tokens"][0] != row["preferred"]):
            recovered.append(row["issue"])
        if (candidate["top_tokens"][0] != row["preferred"]
                and metrics_by_arm["champion"]["top_tokens"][0] == row["preferred"]):
            lost.append(row["issue"])
    control_regressions = [r["issue"] for r in controls
                           if r["measurements"]["champion"]["top_tokens"][0] !=
                           r["measurements"]["candidate"]["top_tokens"][0]]
    passed = len(beats_both) == len(filter_targets) == 2 and bool(recovered) and not lost and not control_regressions
    return {"passed": passed, "margin_improved_by_0.125_over_both": beats_both,
            "greedy_recoveries_over_both": recovered, "greedy_regressions": lost,
            "control_top_token_changed": control_regressions}


@torch.inference_mode()
def run(fixture, output):
    _, _, champion, weights, replay = load_replay()
    layer = replay.layer.self_attn
    if layer.is_sliding or not layer.is_kv_shared_layer:
        raise ValueError("Expected the E4B layer 41 global query projection")
    measurements = [harvest(replay, row) for row in fixture["fit"]]
    candidate, random, fit = fit_factors(measurements)
    destination = output.parent / "v41_adapters"
    shas = {name: save_adapter(destination / name, champion, weights, factors)
            for name, factors in (("candidate", candidate), ("random", random))}
    reloaded = [saved_factors(destination / arm) for arm in ("candidate", "random")]
    for target, control in zip(*reloaded, strict=True):
        if not torch.equal(target.flatten().abs().sort().values, control.flatten().abs().sort().values):
            raise ValueError("Random factors fail to match the programmed weight magnitudes")
    results = screen(replay, fixture["validation"], *reloaded)
    return {"champion_sha256": CHAMPION_SHA, "adapter_sha256": shas, "layer_index": LAYER, "rank": 1,
            "ridge": RIDGE, "query_fraction": QUERY_FRACTION, "input_columns": SPARSITY, "fit": fit,
            "results": results, "heldout_gate": assesses(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    packed = args.fixtures.read_bytes()
    if hashlib.sha256(packed).hexdigest() != args.sha or transformers.__version__ != "5.13.1":
        raise ValueError("The evaluation fixture and Transformers wheel must be pinned")
    fixture = json.loads(gzip.decompress(packed))
    report = run(fixture, args.output)
    report["fixture_sha256"] = args.sha
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["heldout_gate"]), flush=True)


if __name__ == "__main__":
    main()
