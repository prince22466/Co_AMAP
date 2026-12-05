"""Fit an all-token LoRA from measured post-failure tool margins."""

import argparse
import gzip
import hashlib
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load, load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from harvest_and_rank_v2 import attach_adapter
from recipe import compile_explicit
from remote_v31_dispatch_replays import (
    ACTIONS, CALL, CHAMPION_SHA, CORPUS_SHA, ROLES, ROOT, read_development_rows,
)

LAYER = 41
DESTINATION = ROOT / "harvest32/v31"
FAIL_ROLE = "true_imm_real_test_fail"
REPAIR_ACTIONS = {"read_file", "edit_file"}
RHO = torch.tensor([0.0, 0.02, 0.035, 0.05, 0.075, 0.10, 0.14, 0.20, 0.28, 0.38])
EPS = 1e-8


def replay_inputs(tokenizer):
    _, snapshots, protected = read_development_rows()
    seed_path = ROOT / "harvest32/clean_v21/real_replays.json"
    native = json.loads(gzip.decompress((DESTINATION / "native_dispatch.json.gz").read_bytes()))
    rows = {row["prompt_sha"]: row for row in native}
    for row in json.loads(seed_path.read_text()):
        issue, role, action = row["issue"], row["true_role"], row["action"]
        if issue not in snapshots or role not in ROLES or action not in ACTIONS or CALL not in row.get("text", ""):
            continue
        if snapshots[issue] in protected:
            raise ValueError(f"Reserved snapshot in seed corpus: {issue}")
        prefix = row["text"].split(CALL, 1)[0] + CALL
        rows.setdefault(row["prompt_sha"], {**row, "dispatch_ids": tokenizer.encode(prefix, add_special_tokens=False)})
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    for row in rows.values():
        if snapshots[row["issue"]] in protected:
            raise ValueError("Reserved snapshot in native dispatch corpus")
        dispatch = row["dispatch_ids"]
        if dispatch[-len(boundary):] != boundary or len(dispatch) >= 4096:
            raise ValueError(f"Invalid native dispatch for {row['prompt_sha']}")
        yield row, snapshots[row["issue"]], row["tokens"][-(4096 - len(dispatch)):] + dispatch


def weights_for(observations, strength):
    counts = Counter((item["snapshot"], item["positive"]) for item in observations)
    groups = Counter(flag for _, flag in counts)
    return torch.tensor([
        (1.0 if item["positive"] else strength) /
        (groups[item["positive"]] * counts[item["snapshot"], item["positive"]])
        for item in observations
    ]).sqrt()


def fit_row(observations, features, gram, desired, select, strength):
    indices = select.nonzero().flatten().tolist()
    if not indices or not any(observations[i]["positive"] for i in indices):
        return None
    weights = weights_for([observations[i] for i in indices], strength)
    kernel = gram[indices][:, indices] * weights[:, None] * weights[None, :]
    regularization = 0.10 * kernel.diagonal().mean().clamp_min(EPS)
    dual = torch.linalg.solve(kernel + regularization * torch.eye(len(indices)), desired[indices] * weights)
    return (features[indices].T @ (weights * dual)).bfloat16()


def write_directions(embedding, tokenizer, action_tokens, post_norm, final_norm):
    def unit(vector):
        return vector / vector.norm().clamp_min(EPS)

    guard_ids = {action_tokens["run_command"]}
    for text in ('<|tool_call>', '<tool_call|>', '<|channel>', '<channel|>', '<|turn>', '<turn|>', '<|"|>',
                 '{', '}', ':', ',', '    ', '\n', 'def', 'self', 'return'):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) == 1:
            guard_ids.add(tokens[0])
    guard_ids.difference_update(action_tokens[name] for name in (*REPAIR_ACTIONS, "submit_patch"))
    read, edit, submit = (unit(embedding[action_tokens[name]].float()) for name in ("read_file", "edit_file", "submit_patch"))
    for geometry, scale in (("embedding", torch.ones_like(post_norm)), ("norm", post_norm * final_norm)):
        guards = torch.stack([unit(embedding[i].float() * scale) for i in sorted(guard_ids)])
        q, _ = torch.linalg.qr(guards.T, mode="reduced")
        for label, direction in (("read", read - submit), ("edit", edit - submit), ("repair", 0.5 * (read + edit) - submit)):
            value = direction * scale
            yield f"{geometry}_{label}", unit(value - q @ (q.T @ value)).bfloat16()


class FinalLayerReplay:
    def __init__(self, model):
        self.model = model
        self.lm = getattr(model.model, "language_model", model.model)
        self.layer = self.lm.layers[LAYER]
        if LAYER != len(self.lm.layers) - 1 or self.layer.enable_moe_block:
            raise ValueError("The measured suffix requires the final dense decoder layer")
        self.embedding = model.get_output_embeddings().weight.detach()

    def capture(self, ids, action_ids):
        return self.capture_positions(ids, [len(ids) - 1], action_ids)[0]

    def capture_positions(self, ids, positions, action_ids, probe_positions=(), retain_probes=0):
        values = {}
        all_positions = [*positions, *probe_positions]
        indexes = torch.tensor(all_positions, device=self.model.device)

        def save(name, value):
            values[name] = value[0, indexes].detach()

        def capture_inputs(_module, args, kwargs):
            if self.layer.hidden_size_per_layer_input:
                value = kwargs.get("per_layer_input", args[1] if len(args) > 1 else None)
                if value is None:
                    raise ValueError("Missing final-layer per-layer input")
                save("pli", value)

        def capture_down(_module, args, output):
            save("h", args[0])
            save("raw", output)

        hooks = [
            self.layer.register_forward_pre_hook(capture_inputs, with_kwargs=True),
            self.layer.pre_feedforward_layernorm.register_forward_pre_hook(lambda _, args: save("residual", args[0])),
            self.layer.mlp.down_proj.register_forward_hook(capture_down),
            self.lm.norm.register_forward_hook(lambda _, _args, output: save("hidden", output)),
        ]
        try:
            result = self.model(input_ids=torch.tensor([ids], device=self.model.device), use_cache=False,
                                logits_to_keep=indexes)
        finally:
            for hook in hooks:
                hook.remove()
        logits = result.logits[0]
        retained = list(range(len(positions)))
        if probe_positions and retain_probes:
            best = logits[len(positions):].topk(2, dim=-1).values.float()
            margins = best[:, 0] - best[:, 1]
            selected = margins.argsort(stable=True)[:retain_probes].tolist()
            retained.extend(len(positions) + index for index in selected)
        return [
            dict(self.finish_capture({name: value[index].clone() for name, value in values.items()},
                                     logits[index], action_ids, len(ids)), position=all_positions[index])
            for index in retained
        ]

    def finish_capture(self, values, logits, action_ids, history_length):
        values["top_ids"] = torch.tensor(sorted(set(logits.topk(12).indices.tolist()) | set(action_ids)),
                                         device=self.model.device)
        values["baseline"] = int(logits.argmax())
        values["raw_norm"] = float(values["raw"].float().norm())
        values["h"] = values["h"].float().cpu()
        reconstructed = self.hidden(values["raw"][None], values)[0].float()
        recorded = values.pop("hidden").float()
        error = float((reconstructed - recorded).norm() / recorded.norm().clamp_min(EPS))
        if not 0.0 <= error <= 0.025:
            raise ValueError(f"Final layer replay relative error {error:.6f} at {history_length} tokens")
        values["reconstruction_error"] = error
        values["origin"] = reconstructed
        reference = logits[values["top_ids"]].float()
        cap = getattr(self.layer.config, "final_logit_softcapping", None)
        if cap:
            reference = cap * torch.atanh((reference / cap).clamp(-0.99999, 0.99999))
        values["reference_logits"] = reference
        return values

    def hidden(self, raw, values):
        layer = self.layer
        output = values["residual"] + layer.post_feedforward_layernorm(raw)
        if layer.hidden_size_per_layer_input:
            branch = layer.act_fn(layer.per_layer_input_gate(output)) * values["pli"]
            output = output + layer.post_per_layer_input_norm(layer.per_layer_projection(branch))
        return self.lm.norm(output * layer.layer_scalar)

    def score(self, raw, values):
        ids = values["top_ids"]
        delta = self.hidden(raw, values).float() - values["origin"]
        logits = values["reference_logits"] + delta @ self.embedding[ids].float().T
        return ids[logits.argmax(dim=1)]

    def actions(self, item, write, masses):
        masses = torch.as_tensor(masses, device=write.device)
        delta = (masses[:, None] * write.float()).to(item["raw"].dtype)
        return self.score(item["raw"] + delta, item).tolist()

    def intervened_token(self, ids, row, write):
        row = row.to(self.model.device)

        def intervene(_module, args, output):
            delta = (args[0] @ row).unsqueeze(-1) * write
            return output + delta

        hook = self.layer.mlp.down_proj.register_forward_hook(intervene)
        try:
            tokens = torch.tensor([ids], device=self.model.device)
            result = self.model(input_ids=tokens, use_cache=False, logits_to_keep=1)
            return int(result.logits[0, -1].argmax())
        finally:
            hook.remove()


def fit_write(replay, observations, write, repairs):
    desired = torch.zeros(len(observations))
    active = torch.zeros(len(observations), dtype=torch.bool)
    for index, item in enumerate(observations):
        if not item["positive"]:
            active[index] = True
            continue
        masses = RHO * item["raw_norm"]
        tokens = replay.actions(item, write, masses)
        for offset, token in enumerate(tokens):
            if token in repairs:
                desired[index] = masses[min(offset + 1, len(masses) - 1)]
                active[index] = True
                break
    return desired, active


def calibrate(replay, observations, features, gram, write, desired, active, repairs, strength):
    snapshots = {item["snapshot"] for item in observations}
    folds = {}
    for snapshot in snapshots:
        train = torch.tensor([item["snapshot"] != snapshot for item in observations]) & active
        folds[snapshot] = fit_row(observations, features, gram, desired, train, strength)
    results = []
    for gain in (1.0, 1.5, 2.0, 3.0):
        recovered = set()
        regressions = Counter()
        fixed = 0
        for item in observations:
            row = folds[item["snapshot"]]
            if row is None:
                continue
            predicted = float(item["h"] @ row.float()) * gain
            limit = float(RHO[-1]) * item["raw_norm"]
            # Evaluate the actual unclipped linear edit while rejecting large transfers.
            if abs(predicted) > limit:
                regressions["out_of_calibration_range"] += 1
                continue
            token = replay.actions(item, write, [predicted])[0]
            if item["positive"] and token in repairs:
                fixed += 1
                recovered.add(item["snapshot"])
            elif not item["positive"] and token != item["baseline"]:
                regressions[item["role"]] += 1
        results.append(dict(gain=gain, recovered=fixed, recovered_snapshots=len(recovered),
                            regressions=dict(regressions)))
    return results


def verify_recoveries(replay, observations, features, gram, write, desired, active, repairs, strength, gain):
    recovered = set()
    for item in observations:
        if not item["positive"] or item["snapshot"] in recovered:
            continue
        train = torch.tensor([other["snapshot"] != item["snapshot"] for other in observations]) & active
        row = fit_row(observations, features, gram, desired, train, strength)
        if row is None:
            continue
        row = (row.float() * gain).bfloat16()
        mass = float(item["h"] @ row.float())
        if replay.actions(item, write, [mass])[0] not in repairs:
            continue
        if replay.intervened_token(item["ids"], row, write) in repairs:
            recovered.add(item["snapshot"])
    return len(recovered)


def compile_adapters(champion, weights, row, write, destination):
    compiled = []
    generator = torch.Generator().manual_seed(31)
    row = row.cpu()
    write = write.cpu()
    random_row = row[torch.randperm(row.numel(), generator=generator)]
    random_write = write[torch.randperm(write.numel(), generator=generator)]
    random_write = random_write * (2 * torch.randint(2, (write.numel(),), generator=generator) - 1)
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        for name, a, b in (("candidate", row, write), ("random", random_row, random_write)):
            ad_name = f"{destination.name.upper()}_failed_check_{name}"
            factors = Path(folder) / f"{ad_name}.safetensors"
            save_file({f"{LAYER}.A": a.contiguous(), f"{LAYER}.B": b.contiguous()}, str(factors))
            out = destination / "adapters" / ad_name
            info = compile_explicit(champion, factors, out, rank=1)
            emitted = load_file(str(out / "adapter_model.safetensors"))
            if any(not torch.equal(value, emitted[key]) for key, value in weights.items()):
                raise ValueError("The compiled adapter changed the champion's existing layers")
            compiled.append(dict(adapter=ad_name, sha256=info["adapter_sha256"], control=name))
    return compiled


def diagnose_dispatch(replay, tokenizer, action_tokens):
    by_token = {token: action for action, token in action_tokens.items()}
    observations = []
    for row, snapshot, truncated in replay_inputs(tokenizer):
        if row["true_role"] != FAIL_ROLE or row["action"] != "submit_patch":
            continue
        full = row["tokens"] + row["dispatch_ids"]
        result = dict(history_tokens=len(full), truncated_tokens=len(truncated))
        for name, ids in (("truncated_action", truncated), ("full_action", full)):
            captured = replay.capture(ids, action_tokens.values())
            result[name] = by_token.get(captured["baseline"], "other_token")
        observations.append((snapshot, result))
        print(json.dumps(result), flush=True)
    summary = {
        "adapter_sha256": CHAMPION_SHA,
        "observed_corpus_sha256": CORPUS_SHA,
        "target_cases": [result for _, result in observations],
        "reproduced_truncated_snapshots": len({snapshot for snapshot, result in observations if result["truncated_action"] == "submit_patch"}),
        "reproduced_full_snapshots": len({snapshot for snapshot, result in observations if result["full_action"] == "submit_patch"}),
    }
    (DESTINATION / "context_diagnostic.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def load_replay():
    assets = json.loads((ROOT / "assets.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(assets["model"], local_files_only=True)
    action_tokens = {}
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    for name in sorted(ACTIONS):
        full = tokenizer.encode(f"{CALL}{name}{{", add_special_tokens=False)
        if full[:len(boundary)] != boundary or len(full) <= len(boundary):
            raise ValueError(f"Cannot align tool action boundary for {name}")
        action_tokens[name] = full[len(boundary)]
    if len(set(action_tokens.values())) != len(action_tokens):
        raise ValueError("Tool action tokens are ambiguous")

    champion = ROOT / "champion.zip"
    with zipfile.ZipFile(champion) as archive:
        raw_weights = archive.read("adapters/wsp_r1/adapter_model.safetensors")
    if hashlib.sha256(raw_weights).hexdigest() != CHAMPION_SHA:
        raise ValueError("Champion weights differ from their pinned SHA-256")
    weights = load(raw_weights)
    model = AutoModelForCausalLM.from_pretrained(
        assets["model"], dtype=torch.bfloat16, device_map="cuda", local_files_only=True, low_cpu_mem_usage=True,
    ).eval()
    replay = FinalLayerReplay(model)
    attach_adapter(replay.lm.layers, weights)
    return tokenizer, action_tokens, champion, weights, replay


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--diagnose-dispatch", action="store_true", help="Compare full-context and truncated target replays.")
    modes.add_argument("--full-context", action="store_true", help="Run V32 with the complete recorded dispatch histories.")
    args = parser.parse_args()
    destination = ROOT / "harvest32" / ("v32" if args.full_context else "v31")
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer, action_tokens, champion, weights, replay = load_replay()
    if args.diagnose_dispatch:
        diagnose_dispatch(replay, tokenizer, action_tokens)
        return
    observations = []
    attempted = Counter()
    admitted = Counter()
    for index, (row, snapshot, truncated) in enumerate(replay_inputs(tokenizer), 1):
        ids = row["tokens"] + row["dispatch_ids"] if args.full_context else truncated
        target = row["true_role"] == FAIL_ROLE and row["action"] == "submit_patch"
        attempted["target" if target else "preservation"] += 1
        captured = replay.capture(ids, action_tokens.values())
        if index % 25 == 0:
            print(f"Captured {index} dispatch states", flush=True)
        if captured["baseline"] != action_tokens[row["action"]]:
            continue
        observations.append({**captured, "snapshot": snapshot, "role": row["true_role"], "positive": target, "ids": ids})
        admitted["target" if target else "preservation"] += 1
    target_snapshots = len({item["snapshot"] for item in observations if item["positive"]})
    print(f"Reproduced {dict(admitted)} across {target_snapshots} target snapshots from {dict(attempted)}", flush=True)

    manifest = dict(adapter_sha256=CHAMPION_SHA, observed_corpus_sha256=CORPUS_SHA, recovery_layer=LAYER,
                    context="full" if args.full_context else "4096",
                    attempted=dict(attempted), admitted=dict(admitted), target_snapshots=target_snapshots,
                    max_reconstruction_relative_error=max((item["reconstruction_error"] for item in observations), default=0.0),
                    calibrations=[], compiled=[])
    if target_snapshots >= 3 and admitted["preservation"]:
        features = torch.stack([item["h"] for item in observations])
        gram = features @ features.T
        repairs = {action_tokens[name] for name in REPAIR_ACTIONS}
        angles = write_directions(replay.embedding, tokenizer, action_tokens,
                                  replay.layer.post_feedforward_layernorm.weight.float(),
                                  replay.lm.norm.weight.float())
        ranked = []
        for label, write in angles:
            desired, active = fit_write(replay, observations, write, repairs)
            eligible = int((desired > 0).sum())
            report = dict(direction=label, oracle_conversions=eligible, fits=[])
            for strength in (3.0, 12.0) if eligible >= 2 else ():
                results = calibrate(replay, observations, features, gram, write, desired, active, repairs, strength)
                report["fits"].append(dict(guard_strength=strength, results=results))
                for item in results:
                    if item["recovered_snapshots"] >= 2 and not item["regressions"]:
                        ranked.append((item, label, strength, write, desired, active))
            manifest["calibrations"].append(report)
            print(json.dumps(report), flush=True)

        ranked.sort(key=lambda row: (row[0]["recovered_snapshots"], row[0]["recovered"], -row[0]["gain"]), reverse=True)
        for selected, label, strength, write, desired, active in ranked:
            verified = verify_recoveries(replay, observations, features, gram, write, desired, active,
                                         repairs, strength, selected["gain"])
            if verified < 2:
                continue
            row = fit_row(observations, features, gram, desired, active, strength)
            row = (row.float() * selected["gain"]).bfloat16()
            manifest["selected"] = {**selected, "direction": label, "guard_strength": strength,
                                    "verified_recovery_snapshots": verified}
            manifest["compiled"] = compile_adapters(champion, weights, row, write, destination)
            break
    else:
        manifest["calibration_gap"] = "Need reproduced failed-check submissions across at least three development snapshots."

    manifest_path = destination / "measured_repair_manifest.json"
    pending = manifest_path.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, indent=2))
    pending.replace(manifest_path)
    print(json.dumps({k: v for k, v in manifest.items() if k != "calibrations"}), flush=True)


if __name__ == "__main__":
    main()
