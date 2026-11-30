"""Program one sparse repair edit at the next corrective code token."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from build_v38_feedback_replays import read_pinned
from recipe import KEY_PREFIX_FMT
from remote_v31_measured_repair import CALL, CHAMPION_SHA, load_replay
from remote_v44_repair_adapter import LAYER, SPARSITY, compile_arms, model_logits, read_margin


CALIBRATION_FRACTION = 0.04
MAX_WRITE_FRACTION = 0.08


def dry_probe(model, layer, row):
    positions = [*range(512, len(row["ids"]) - 1, 512), len(row["ids"]) - 1]
    captured = {}

    def collect(_layer, args, outputs):
        captured["activations"] = args[0][0, positions].float().cpu()
        captured["write_norm"] = outputs[0, positions[-1]].float().norm().cpu()

    with layer.register_forward_hook(collect):
        logits = model_logits(model, layer, row["ids"], row["options"])
    return {**row, **captured, "logits": logits}


def read_factor(targets, controls):
    target = torch.stack([row["activations"][-1] for row in targets])
    control = torch.stack([row["activations"][-1] for row in controls])
    history = torch.cat([row["activations"][:-1] for row in (*targets, *controls)])
    features = torch.cat((target, control * (2 * len(target) / len(control)) ** 0.5,
                          history * (2 * len(target) / len(history)) ** 0.5))
    desired = torch.cat((torch.ones(len(target)), torch.zeros(len(features) - len(target))))
    mean = target.mean(dim=0)
    contrast = mean - control.mean(dim=0)
    response = mean * contrast / features.square().mean(dim=0).clamp_min(1e-9)
    support = response.topk(SPARSITY).indices
    matrix = features[:, support]
    gram = matrix.T @ matrix
    ridge = torch.eye(len(support)) * gram.diag().mean().clamp_min(1e-9) * 0.3
    values = torch.linalg.solve(gram + ridge, matrix.T @ desired)
    factor = torch.zeros(features.shape[1])
    factor[support] = values
    factor = factor.bfloat16()
    return factor, {"target_signal": (target @ factor.float()).tolist(),
                    "verified_submit_signal": (control @ factor.float()).tolist(),
                    "history_signal_rms": float((history @ factor.float()).square().mean().sqrt())}


def write_factor(model, layer, targets, controls, read):
    embedding = model.get_output_embeddings().weight.detach()
    wanted = torch.stack([
        (embedding[row["options"][0]].float() - embedding[row["options"][1]].float()).cpu() for row in targets
    ])
    _, singular, basis = torch.linalg.svd(torch.nn.functional.normalize(wanted), full_matrices=False)
    basis = basis[singular > singular.max() * 1e-5]
    measurements = []
    norm = torch.stack([row["write_norm"] for row in targets]).median()
    calibration = norm * CALIBRATION_FRACTION
    a = read[None].to(model.device)
    for direction in basis:
        b = (direction * calibration)[:, None].bfloat16().to(model.device)
        effects = []
        for row in (*targets, *controls):
            values = model_logits(model, layer, row["ids"], row["options"], (a, b))
            expected = row["expected"]
            effects.append(read_margin(values, expected) - read_margin(row["logits"], expected))
        measurements.append(torch.stack(effects))
    design = torch.stack(measurements, dim=1)
    weighted = design.clone()
    weighted[len(targets):] *= 2.0
    requested = torch.cat((torch.ones(len(targets)), torch.zeros(len(controls))))
    gram = weighted.T @ weighted
    penalties = torch.eye(len(basis)) * (0.35 * gram.diag().mean() + 1e-3)
    coefficients = torch.linalg.solve(gram + penalties, weighted.T @ requested)
    limit = MAX_WRITE_FRACTION / CALIBRATION_FRACTION
    coefficients *= min(1.0, limit / float(coefficients.norm().clamp_min(1e-9)))
    factor = ((coefficients @ basis) * calibration).bfloat16()
    if not torch.isfinite(factor).all() or not torch.count_nonzero(factor):
        raise ValueError("Finite calibration did not produce a usable weight edit")
    return factor, {"measured_margin_changes": design.tolist(), "coefficients": coefficients.tolist(),
                    "write_fraction": float(factor.float().norm() / norm)}


def code_row(row):
    return {"issue": row["issue"], "ids": row["tokens"],
            "options": [row["target_token"], row["previous_source_token"]], "expected": 0,
            "kind": "corrective_code"}


def protection_row(row, boundary, tools):
    return {"issue": row["issue"], "ids": row["tokens"] + boundary, "options": list(tools.values()),
            "expected": list(tools).index(row["action"]), "kind": "protected_action"}


def screen(model, layer, rows, factors):
    arms = {"champion": None, **{arm: tuple(x.to(model.device) for x in values) for arm, values in factors.items()}}
    results = []
    for row in rows:
        result = {"issue": row["issue"], "kind": row["kind"]}
        for arm, edit in arms.items():
            logits = model_logits(model, layer, row["ids"], row["options"], edit)
            result[arm] = {"winning_token": row["options"][int(logits.argmax())],
                           "expected_margin": float(read_margin(logits, row["expected"]))}
        results.append(result)
        print(json.dumps(result), flush=True)
    return results


def promotion_screen(results):
    targets = [row for row in results if row["kind"] == "corrective_code"]
    protection = [row for row in results if row["kind"] == "protected_action"]
    improved = [r["issue"] for r in targets if r["candidate"]["expected_margin"] >= max(
        r["champion"]["expected_margin"], r["random"]["expected_margin"]) + 0.125]
    recovered = [r["issue"] for r in targets if r["candidate"]["expected_margin"] > 0 >=
                 r["champion"]["expected_margin"]]
    supported = [r["issue"] for r in targets if r["issue"] in improved and r["candidate"]["expected_margin"] > 0]
    changed = [r["issue"] for r in protection
               if r["candidate"]["winning_token"] != r["champion"]["winning_token"]]
    return {"continue_to_native_replay": bool(supported and not changed),
            "positive_margin_recoveries": recovered, "improved_over_both_controls": improved,
            "protected_action_token_changes": changed}


@torch.inference_mode()
def rescreen(corpus, saved):
    tokenizer, tools, _, champion, replay = load_replay()
    initial = json.loads((saved / "initial_summary.json").read_bytes())
    if (initial["corpus_sha256"] != corpus["initial_probe_corpus_sha256"]
            or initial["adapter_sha256"]["champion"] != CHAMPION_SHA or initial["layer"] != LAYER):
        raise ValueError("The saved adapters do not match the original fit")
    extra = tuple(f"{KEY_PREFIX_FMT.format(layer=LAYER)}.lora_{key}.weight" for key in "AB")
    factors = {}
    for arm in ("candidate", "random"):
        path = saved / "adapters" / arm / "adapter_model.safetensors"
        read_pinned(path, initial["adapter_sha256"][arm])
        tensors = load_file(str(path))
        if set(tensors) != set(champion) | set(extra) or any(
                not torch.equal(weights, tensors[name]) for name, weights in champion.items()):
            raise ValueError(f"{arm} does not preserve the original champion weights")
        factors[arm] = tuple(tensors[name] for name in extra)
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    checks = [code_row(row) for row in corpus["validation"]]
    checks += [protection_row(row, boundary, tools) for row in corpus["validation_protection"]]
    if len(checks) != 7 or len(corpus["validation"]) != 1:
        raise ValueError("Expected the corrected Requests probe and six preservation cases")
    results = screen(replay.model, replay.lm.layers[LAYER].mlp.down_proj, checks, factors)
    return {"layer": LAYER, "adapter_sha256": initial["adapter_sha256"], "fitted_adapter_reused": True,
            "validation": results, "promotion": promotion_screen(results)}


@torch.inference_mode()
def run(corpus, output):
    tokenizer, tools, champion, original, replay = load_replay()
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    layer = replay.lm.layers[LAYER].mlp.down_proj
    fit_issues = {r["issue"] for r in corpus["fitting"]}
    passing = [protection_row(row, boundary, tools) for row in corpus["fitting_protection"]]
    if len(fit_issues) != 4 or {r["issue"] for r in passing} != fit_issues:
        raise ValueError("Expected four verified fitting issues and their successful-submission controls")
    tests = [code_row(row) for row in corpus["validation"]]
    tests += [protection_row(row, boundary, tools) for row in corpus["validation_protection"]]
    if len(tests) != 7 or fit_issues & {r["issue"] for r in tests}:
        raise ValueError("The validation rows must come from separate snapshots")
    targets = [dry_probe(replay.model, layer, code_row(row)) for row in corpus["fitting"]]
    controls = [dry_probe(replay.model, layer, row) for row in passing]
    read, read_info = read_factor(targets, controls)
    write, write_info = write_factor(replay.model, layer, targets, controls, read)
    shas, factors = compile_arms(champion, output, read, write, original)
    results = screen(replay.model, layer, tests, factors)
    return {"layer": LAYER, "sparse_coordinates": SPARSITY, "adapter_sha256": {"champion": CHAMPION_SHA, **shas},
            "fitting_issues": sorted(fit_issues), "read_fit": read_info, "write_fit": write_info,
            "validation": results, "promotion": promotion_screen(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--saved-fit", type=Path, help="Reuse the saved original adapter tensors")
    args = parser.parse_args()
    corpus = json.loads(gzip.decompress(read_pinned(args.corpus, args.sha)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = rescreen(corpus, args.saved_fit) if args.saved_fit else run(corpus, args.output.parent)
    report = result | {"corpus_sha256": args.sha}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["promotion"]), flush=True)


if __name__ == "__main__":
    main()
