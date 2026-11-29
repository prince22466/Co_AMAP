"""Refit the V32 repair edit while penalizing changes along tool trajectories."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file

from recipe import KEY_PREFIX_FMT
from remote_v31_measured_repair import (
    CALL, CHAMPION_SHA, CORPUS_SHA, EPS, FAIL_ROLE, LAYER, REPAIR_ACTIONS, RHO, ROOT,
    compile_adapters, fit_write, load_replay, replay_inputs,
)

DESTINATION = ROOT / "harvest32/v33"
SOURCE = ROOT / "harvest32/v32"
MARGIN_PROBES = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064)


def guarded_positions(row, tokenizer, boundary):
    history, decision = row["tokens"], row["dispatch_ids"]
    start = len(history)
    dispatch = start + len(decision) - 1
    thought = max(0, len(decision) - len(boundary))
    positions = {
        max(start - 129, 0): "history",
        max(start - 25, 0): "history",
        max(start - 1, 0): "history",
    }
    for offset in (0, thought // 4, thought // 2, (3 * thought) // 4, thought - 1):
        if 0 <= offset < thought:
            positions[start + offset] = "thought"
    ids = history + decision
    # Retain the actual reference argument tokens when their dispatch prefix is exact.
    if (row["true_role"], row["action"]) != (FAIL_ROLE, "submit_patch"):
        continuation = row.get("native_output_ids")
        if continuation is None:
            continuation = tokenizer.encode(row.get("text", ""), add_special_tokens=False)
        if continuation[:len(decision)] == decision:
            tail = continuation[len(decision):len(decision) + 192]
            ids += tail
            for offset in (0, 3, 15, 47, 95, 159):
                if offset < len(tail):
                    positions[dispatch + 1 + offset] = "tool_arguments"
    positions[dispatch] = "dispatch"
    return ids, sorted(positions.items())


def thought_probe_positions(row, boundary, fixed, max_probes=96):
    start = len(row["tokens"])
    length = max(0, len(row["dispatch_ids"]) - len(boundary))
    available = [index for index in range(start, start + length) if index not in fixed]
    if len(available) <= max_probes:
        return available
    return [available[i * (len(available) - 1) // (max_probes - 1)] for i in range(max_probes)]


def collect_states(replay, tokenizer, actions, dense_thought=False):
    boundary = tokenizer.encode(CALL, add_special_tokens=False)
    records, counts = [], Counter()
    for index, (row, snapshot, _) in enumerate(replay_inputs(tokenizer), 1):
        ids, positions = guarded_positions(row, tokenizer, boundary)
        phase_for = dict(positions)
        probes = thought_probe_positions(row, boundary, phase_for) if dense_thought else []
        captures = replay.capture_positions(ids, list(phase_for), actions.values(), probes, 16)
        dispatch_state = next(state for state in captures if phase_for.get(state["position"]) == "dispatch")
        if dispatch_state["baseline"] == actions[row["action"]]:
            for state in captures:
                position = state["position"]
                phase = phase_for.get(position, "thought")
                target = phase == "dispatch" and row["true_role"] == FAIL_ROLE and row["action"] == "submit_patch"
                group = "dispatch" if phase == "dispatch" else "sequence"
                if target:
                    group = "target"
                counts["target" if target else phase] += 1
                if position not in phase_for:
                    counts["extra_thought_guards"] += 1
                records.append(dict(
                    state, snapshot=snapshot, group=group, phase=phase, positive=target, role=row["true_role"],
                    ids=ids[:position + 1] if target else None,
                ))
        if index % 25 == 0:
            print(f"Captured {index} complete histories and {len(records)} token states", flush=True)
    return records, counts


def load_v32_factors():
    manifest = json.loads((SOURCE / "measured_repair_manifest.json").read_text())
    entry = next(entry for entry in manifest["compiled"] if entry["control"] == "candidate")
    path = SOURCE / "adapters" / entry["adapter"] / "adapter_model.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Unexpected V32 adapter hash")
    tensors = load_file(str(path))
    prefix = KEY_PREFIX_FMT.format(layer=LAYER)
    return entry["sha256"], tensors[prefix + ".lora_A.weight"].flatten(), tensors[prefix + ".lora_B.weight"].flatten()


def shift_summary(projections, raw_norm):
    relative = projections.abs() / raw_norm.clamp_min(EPS)
    return dict(
        rms=float(relative.square().mean().sqrt()),
        p95=float(relative.quantile(0.95)),
        maximum=float(relative.max()),
    )


def guarded_radii(replay, records, write):
    """Find the first measured next-token flip in either direction for each guard."""
    radii = []
    for item in records:
        if item["group"] != "sequence":
            radii.append(MARGIN_PROBES[-1])
            continue
        doses = [item["raw_norm"] * probe for probe in MARGIN_PROBES]
        tokens = replay.actions(item, write, doses + [-dose for dose in doses])
        positive, negative = tokens[:len(doses)], tokens[len(doses):]
        radii.append(next(
            (probe for probe, up, down in zip(MARGIN_PROBES, positive, negative, strict=True)
             if up != item["baseline"] or down != item["baseline"]),
            MARGIN_PROBES[-1],
        ))
    return torch.tensor(radii, device=write.device)


class GuardFit:
    def __init__(self, records, desired, active, device, radii=None):
        self.records = records
        self.features = torch.stack([item["h"] for item in records]).to(device)
        self.kernel = self.features @ self.features.T
        self.norms = torch.tensor([item["raw_norm"] for item in records], device=device)
        self.desired = desired.to(device)
        self.active = active.tolist()
        self.device = device
        self.folds = {snapshot: [i for i, item in enumerate(records) if item["snapshot"] == snapshot]
                      for snapshot in {item["snapshot"] for item in records}}
        self.guard = torch.tensor([item["group"] == "sequence" for item in records], device=device)
        self.guard_reference = self.norms[self.guard].median()
        self.guard_weights = self.guard_reference / self.norms.clamp_min(EPS)
        if radii is not None:
            self.guard_weights *= (0.012 / radii).clamp(0.35, 8.0)

    def fit(self, excluded, sequence_strength):
        indices = [i for i, item in enumerate(self.records) if self.active[i] and item["snapshot"] != excluded]
        indexed = torch.tensor(indices, device=self.device)
        counts = Counter((self.records[i]["snapshot"], self.records[i]["group"]) for i in indices)
        groups = Counter(group for _, group in counts)
        if groups["target"] == 0:
            return None
        strengths = {"target": 1.0, "dispatch": 3.0, "sequence": sequence_strength}
        weights = torch.tensor([
            strengths[item["group"]] / (groups[item["group"]] * counts[item["snapshot"], item["group"]])
            for item in (self.records[i] for i in indices)
        ], device=self.device).sqrt()
        weights *= torch.where(self.guard[indexed], self.guard_weights[indexed], 1)
        kernel = self.kernel[indexed[:, None], indexed[None, :]] * weights[:, None] * weights[None, :]
        regularization = 0.1 * kernel.diagonal().mean().clamp_min(EPS)
        kernel.diagonal().add_(regularization)
        dual = torch.linalg.solve(kernel, self.desired[indexed] * weights)
        return (self.features[indexed].T @ (weights * dual)).bfloat16()

    def held_out_masses(self, rows, gain):
        masses = torch.zeros_like(self.norms)
        for snapshot, positions in self.folds.items():
            indexes = torch.tensor(positions, device=self.device)
            row = (rows[snapshot].float() * gain).bfloat16()
            masses[indexes] = self.features[indexes] @ row.float()
        return masses


def evaluate(replay, solver, write, repair_ids, masses, strength, gain):
    recovered = set()
    repairs = 0
    regressions = Counter()
    values = masses.tolist()
    for index, item in enumerate(solver.records):
        if item["group"] == "sequence":
            continue
        if abs(values[index]) > float(RHO[-1]) * item["raw_norm"]:
            regressions["out_of_calibration_range"] += 1
            continue
        token = replay.actions(item, write, [values[index]])[0]
        if item["positive"] and token in repair_ids:
            repairs += 1
            recovered.add(item["snapshot"])
        elif not item["positive"] and token != item["baseline"]:
            regressions[item["role"]] += 1
    return dict(sequence_strength=strength, gain=gain, recovered=repairs, recovered_snapshots=len(recovered),
                dispatch_regressions=dict(regressions),
                sequence_shift=shift_summary(masses[solver.guard], solver.norms[solver.guard]))


def verify_recoveries(replay, solver, rows, write, repair_ids, masses, gain):
    recovered = set()
    for item, mass in zip(solver.records, masses.tolist(), strict=True):
        snapshot = item["snapshot"]
        if not item["positive"] or snapshot in recovered:
            continue
        if replay.actions(item, write, [mass])[0] in repair_ids:
            row = (rows[snapshot].float() * gain).bfloat16()
            if replay.intervened_token(item["ids"], row, write) in repair_ids:
                recovered.add(snapshot)
    return len(recovered)


def sequence_changes(replay, solver, write, masses):
    changed = Counter()
    for item, mass in zip(solver.records, masses.tolist(), strict=True):
        if item["group"] == "sequence" and replay.actions(item, write, [mass])[0] != item["baseline"]:
            changed[item["phase"]] += 1
    return dict(changed)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--margin-guards", action="store_true", help="Weight sequence guards by measured token sensitivity.")
    modes.add_argument("--dense-thought-guards", action="store_true", help="Probe more of the reasoning trajectory and retain vulnerable tokens.")
    args = parser.parse_args()
    margin_guards = args.margin_guards or args.dense_thought_guards
    destination = DESTINATION
    guard_method = "activation_norm"
    if args.margin_guards:
        destination, guard_method = ROOT / "harvest32/v34", "token_margin"
    elif args.dense_thought_guards:
        destination, guard_method = ROOT / "harvest32/v35", "dense_thought_token_margin"
    tokenizer, actions, champion, weights, replay = load_replay()
    v32_sha, v32_row, write = load_v32_factors()
    write = write.to(replay.model.device)
    records, counts = collect_states(replay, tokenizer, actions, dense_thought=args.dense_thought_guards)
    snapshots = {item["snapshot"] for item in records if item["positive"]}
    if len(snapshots) < 3 or not counts["thought"] or not counts["dispatch"]:
        raise ValueError("Insufficient reproducible snapshots or sequence controls")
    repair_ids = {actions[action] for action in REPAIR_ACTIONS}
    desired, active = fit_write(replay, records, write, repair_ids)
    radii = guarded_radii(replay, records, write) if margin_guards else None
    solver = GuardFit(records, desired, active, write.device, radii=radii)
    manifest = dict(
        champion_sha256=CHAMPION_SHA, observed_corpus_sha256=CORPUS_SHA, v32_sha256=v32_sha,
        role_counts=dict(counts), target_snapshots=len(snapshots), tested=[], compiled=[],
        guard_method=guard_method,
    )
    if radii is not None:
        manifest["guard_radius_counts"] = dict(Counter(round(radius, 3) for radius in radii[solver.guard].tolist()))
    baseline = solver.features @ v32_row.float().to(write.device)
    manifest["v32_sequence_shift"] = shift_summary(baseline[solver.guard], solver.norms[solver.guard])
    manifest["v32_sequence_changes"] = sequence_changes(replay, solver, write, baseline)
    print("Captured roles", json.dumps(dict(counts)), "V32 off-dispatch shift", manifest["v32_sequence_shift"], flush=True)
    ranked = []
    strengths = (12.0, 35.0) if margin_guards else (1.0, 4.0, 12.0, 35.0)
    for strength in strengths:
        rows = {snapshot: solver.fit(snapshot, strength) for snapshot in solver.folds}
        if any(row is None for row in rows.values()):
            continue
        for gain in (0.8, 1.0, 1.25, 1.5, 2.0):
            masses = solver.held_out_masses(rows, gain)
            result = evaluate(replay, solver, write, repair_ids, masses, strength, gain)
            eligible = result["recovered_snapshots"] >= 2 and not result["dispatch_regressions"]
            if margin_guards and eligible:
                result["held_out_sequence_changes"] = sequence_changes(replay, solver, write, masses)
            manifest["tested"].append(result)
            print(json.dumps(result), flush=True)
            if eligible:
                ranked.append((result, rows, masses))

    ranked.sort(key=lambda value: (
        -value[0]["recovered_snapshots"],
        sum(value[0].get("held_out_sequence_changes", {}).values()),
        value[0]["sequence_shift"]["p95"],
    ))
    destination.mkdir(parents=True, exist_ok=True)
    for result, rows, masses in ranked:
        gained = verify_recoveries(replay, solver, rows, write, repair_ids, masses, result["gain"])
        if gained < 2:
            continue
        row = (solver.fit(None, result["sequence_strength"]).float() * result["gain"]).bfloat16()
        guard_mass = solver.features[solver.guard] @ row.float()
        compiled_shift = shift_summary(guard_mass, solver.norms[solver.guard])
        if "held_out_sequence_changes" not in result:
            result["held_out_sequence_changes"] = sequence_changes(replay, solver, write, masses)
        manifest["selected"] = {
            **result, "verified_recovery_snapshots": gained, "compiled_sequence_shift": compiled_shift,
        }
        manifest["compiled"] = compile_adapters(champion, weights, row, write, destination)
        break

    report = destination / "measured_repair_manifest.json"
    pending = report.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, indent=2))
    pending.replace(report)
    print(json.dumps({k: v for k, v in manifest.items() if k != "tested"}), flush=True)


if __name__ == "__main__":
    main()
