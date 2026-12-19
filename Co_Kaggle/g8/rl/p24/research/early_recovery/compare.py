"""Reconcile and pair 864-step P24 cold-recovery development receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from .evaluate import BOUNDARIES, CASES, COMPONENTS, PARTITIONS, PHASES, STEPS

PAIR_KEYS = (
    "case", "scenario", "steps", "scenario_seed", "simulator_seeds", "meter",
    "config_sha256", "runtime_and_controller_fingerprint", "evaluator_sha256",
)
ENERGY_KEYS = ("gas_boiler", "ashp", "hydronic_pump", "chiller_ac", "fan", "electric_total")
INVENTORY_KEYS = ("cvs", "interior_mass", "tank")
FIRST_LEAD_TICK = PARTITIONS["first_lead"][0]
FIRST_CENSORED_TICK = PARTITIONS["third_lead"][0]
OCCUPANCY_EDGE_TICKS = (288, 576, 864)
TOL = 1e-10


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def near(x, y):
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=TOL)


def subtract(x, y, keys=None):
    return {k: x[k] - y[k] for k in (x if keys is None else keys)}


def score(row):
    return {"loss": row["mean_loss"], **row["loss_components"]}


def gate(scores, baseline):
    return {
        "loss_at_least_15_percent_lower": scores["loss"] <= 0.85 * baseline["loss"],
        "weighted_energy_lower": scores["energy"] < baseline["energy"],
        "weighted_carbon_lower": scores["carbon"] < baseline["carbon"],
        "weighted_discomfort_no_higher": scores["comfort"] <= baseline["comfort"],
    }


def validate(row, case, arm):
    if (row["arm"] != arm or row["case"] != case or row["scenario"] != CASES[case]
        or row["steps"] != STEPS or row["terminated"] or row["truncated"]
        or row["full_episode"] or row["meter"] != "stock"):
        raise ValueError(f"Unexpected run identity: {case}/{arm}")
    seeds = row["simulator_seeds"]
    if (set(seeds) != {"occupancy", "convection"}
        or seeds["convection"] != (seeds["occupancy"] + 1) % (2**32)):
        raise ValueError(f"Unexpected seed pair: {case}/{arm}")
    if set(row["phases"]) != set(PHASES) or set(row["boundaries"]) != {str(x) for x in BOUNDARIES}:
        raise ValueError("Missing or unexpected diagnostic phases")
    if set(row["loss_components"]) != set(COMPONENTS):
        raise ValueError("Missing or unknown loss component")
    for name, pair in PHASES.items():
        p = row["phases"][name]
        n = pair[1] - pair[0] + 1
        components = p["weighted_loss_components"]
        energy = p["simulator_energy_kwh"]
        if (p["step_range_inclusive"] != list(pair) or p["steps"] != n
            or sum(p["controller_schedule_step_counts"].values()) != n
            or set(energy) != set(ENERGY_KEYS) or set(components) != set(COMPONENTS)
            or not all(finite(x) and x >= 0 for x in [*energy.values(), *components.values()])
            or not all(finite(x) for x in (p["score_sum"], p["modeled_coil_net_kwh"]))
            or not near(p["score_sum"], n * math.fsum(components.values()))
            or not near(energy["electric_total"], math.fsum(energy[k] for k in ENERGY_KEYS[1:-1]))):
            raise ValueError(f"Unreconciled phase {name}: {case}/{arm}")
        for key in ("actions_sha256", "reward_and_coil_sha256"):
            if len(p[key]) != 64 or len(bytes.fromhex(p[key])) != 32:
                raise ValueError(f"Invalid phase digest {name}/{key}")
    all_phase = row["phases"]["all"]
    if (not finite(row["mean_loss"]) or not near(all_phase["score_sum"]/STEPS, row["mean_loss"])
        or any(not near(v, all_phase["weighted_loss_components"][k])
               for k, v in row["loss_components"].items())):
        raise ValueError("Episode mean does not reconcile to diagnostics")
    for metric, keys in (("weighted_loss_components", COMPONENTS), ("simulator_energy_kwh", ENERGY_KEYS)):
        for k in keys:
            weight_steps = metric == "weighted_loss_components"
            part_sum = math.fsum(row["phases"][p][metric][k] *
                                 (row["phases"][p]["steps"] if weight_steps else 1)
                                 for p in PARTITIONS)
            if not near(part_sum, all_phase[metric][k] * (STEPS if weight_steps else 1)):
                raise ValueError(f"Phase totals do not reconcile for {metric}/{k}")
    raw = row.get("raw_steps")
    if raw is not None and ([step["tick"] for step in raw] != list(range(1, STEPS + 1))
                            or any(len(bytes.fromhex(step["action_sha256"])) != 32 for step in raw)):
        raise ValueError("Per-tick records are incomplete or malformed")
    return row


def pair(new, ref):
    for k in PAIR_KEYS:
        if new[k] != ref[k]:
            raise ValueError(f"Pairs mismatch on {k} for {new['case']}/{new['arm']}/{ref['arm']}")
    out = {}
    for phase in PHASES:
        a, b = new["phases"][phase], ref["phases"][phase]
        if (a["utc_time_range"] != b["utc_time_range"] or
            a["controller_schedule_step_counts"] != b["controller_schedule_step_counts"] or
            a["occupied_constraints"]["occupied_zone_steps"] != b["occupied_constraints"]["occupied_zone_steps"]):
            raise ValueError(f"Scheduled/true occupied time is unmatched in {phase}")
        out[phase] = {
            "loss": (a["score_sum"] - b["score_sum"])/a["steps"],
            "weighted_loss_components": subtract(a["weighted_loss_components"], b["weighted_loss_components"]),
            "simulator_energy_kwh": subtract(a["simulator_energy_kwh"], b["simulator_energy_kwh"]),
            "occupied_constraints": subtract(a["occupied_constraints"], b["occupied_constraints"]),
            "modeled_coil_net_kwh": a["modeled_coil_net_kwh"] - b["modeled_coil_net_kwh"],
            "commands_match": a["actions_sha256"] == b["actions_sha256"],
            "reward_and_coil_match": a["reward_and_coil_sha256"] == b["reward_and_coil_sha256"],
        }
    boundary = {}
    for key, a in new["boundaries"].items():
        b = ref["boundaries"][key]
        if a["end_timestamp"] != b["end_timestamp"]:
            raise ValueError(f"Boundary {key} has unmatched timestamp")
        inventory = subtract(a["thermal_inventory_above_294k"], b["thermal_inventory_above_294k"],
                             INVENTORY_KEYS)
        boundary[key] = {
            "thermal_inventory_kwh_delta": inventory,
            # No credit for hotter tank buying a colder slab, or vice versa.
            "sum_of_inventory_shortfalls_kwh": sum(max(0., -v) for v in inventory.values()),
            "cached_tank_temperature_k_delta": a["cached_tank_temperature_k"] - b["cached_tank_temperature_k"],
            "room_metrics_delta": subtract(a["room_temperature_metrics_vs_day_band"],
                                           b["room_temperature_metrics_vs_day_band"]),
        }
    raw_new, raw_ref = new.get("raw_steps"), ref.get("raw_steps")
    changed = ([a["tick"] for a, b in zip(raw_new, raw_ref, strict=True)
                if a["action_sha256"] != b["action_sha256"]]
               if raw_new is not None and raw_ref is not None else None)
    if changed is not None and bool(changed) == out["all"]["commands_match"]:
        raise ValueError("Per-tick command comparison conflicts with whole-run digest")
    if new["arm"] == "candidate" and ref["arm"] == "p23":
        pre = out["before_first_lead"]
        if (not pre["commands_match"] or not pre["reward_and_coil_match"]
            or pre["loss"] != 0. or new["boundaries"][str(FIRST_LEAD_TICK-1)]
            != ref["boundaries"][str(FIRST_LEAD_TICK-1)]):
            raise ValueError("Candidate and P23 were not exactly equal before frozen early decision window")
        if changed and changed[0] < FIRST_LEAD_TICK:
            raise ValueError("Candidate diverged before first permitted early decision")
        if not out["all"]["commands_match"] and changed and changed[0] >= FIRST_CENSORED_TICK:
            raise ValueError("Candidate never diverged until the censored last recovery")
        if out["all"]["commands_match"] and not out["all"]["reward_and_coil_match"]:
            raise ValueError("Equal commands yielded different replay reward/coil")
    occupancy_edge_diagnostics = {}
    if raw_new is not None and raw_ref is not None:
        for tick in OCCUPANCY_EDGE_TICKS:
            a, b = raw_new[tick-1], raw_ref[tick-1]
            occupancy_edge_diagnostics[str(tick)] = {
                "end_timestamp": new["boundaries"][str(tick)]["end_timestamp"],
                "controller_mode": a["mode"],
                "weighted_loss_components_delta": subtract(a["loss_components"], b["loss_components"]),
                "max_occupied_comfort_gap_k_new": a["max_occupied_comfort_gap_k"],
                "max_occupied_comfort_gap_k_ref": b["max_occupied_comfort_gap_k"],
            }
    gas_saved = -out["all"]["simulator_energy_kwh"]["gas_boiler"]
    terminal = boundary[str(STEPS)]["sum_of_inventory_shortfalls_kwh"]
    return {
        "loss_fraction_reduction": 1. - new["mean_loss"]/ref["mean_loss"],
        "first_changed_tick": changed[0] if changed else None,
        "changed_tick_count": None if changed is None else len(changed),
        "phases": out,
        "boundaries": boundary,
        "occupancy_edge_diagnostics": occupancy_edge_diagnostics,
        "terminal_shortfall_less_than_gas_saved": gas_saved > 0. and terminal < gas_saved,
        "terminal_gas_saving_less_thermal_shortfall_kwh": gas_saved - terminal,
    }


def compact(row, path):
    return {
        **{k: v for k, v in row.items() if k != "raw_steps"},
        "individual_receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build(folder, *, include_candidates=False, candidate_suffix="candidate"):
    arms = ("p20", "p23", "candidate") if include_candidates else ("p20", "p23")
    runs, comparisons = {}, {}
    for case in CASES:
        paths = {arm: folder/f"{case}-{candidate_suffix if arm == 'candidate' else arm}.json"
                 for arm in arms}
        rows = {arm: validate(json.loads(p.read_text()), case, arm) for arm, p in paths.items()}
        comparisons[case] = {"p23_minus_p20": pair(rows["p23"], rows["p20"])}
        if include_candidates:
            comparisons[case].update({f"candidate_minus_{arm}": pair(rows["candidate"], rows[arm])
                                      for arm in ("p20", "p23")})
        runs[case] = {arm: compact(row, paths[arm]) for arm, row in rows.items()}
    for arm in arms:
        if runs["b2"][arm]["simulator_seeds"] != runs["b7"][arm]["simulator_seeds"]:
            raise ValueError("Different seed pairs across development buildings")
        if runs["b2"][arm]["candidate_source_sha256"] != runs["b7"][arm]["candidate_source_sha256"]:
            raise ValueError("Candidate source mismatch across development buildings")
    scores = {
        arm: {k: fmean(score(runs[case][arm])[k] for case in CASES)
              for k in ("loss", *COMPONENTS)}
        for arm in arms
    }
    evaluated_arm = "candidate" if include_candidates else "p23"
    return {
        "scope": "Development only. Two Fairbanks buildings, one paired seed, 864 stock-simulator decisions.",
        "target": "15% lower paired loss than P20, with strictly lower normalized energy and carbon and no higher normalized discomfort.",
        "measurement_note": "Simulator-accounted kWh and weighted normalized loss terms are separate; neither is an actual building measurement.",
        "horizon_note": "Starts Sunday at 06:00, ends Wednesday at 06:00; Wednesday's occupied follow-through is not observed.",
        "case_weighting": "equal weight per development building",
        "full_gate_run": False,
        "scores": scores,
        "target_diagnostic_arm": evaluated_arm,
        "candidate_receipt_suffix": candidate_suffix if include_candidates else None,
        "development_target_checks": gate(scores[evaluated_arm], scores["p20"]),
        "cases": runs,
        "comparisons": comparisons,
    }


def publication(receipt):
    """Keep replay identifiers, endpoint evidence and interpretable window totals."""
    windows = {
        "before_first_intervention": ("before_first_lead",),
        "first_intervention": ("first_lead",),
        "first_normal_recovery": ("first_regular_recovery",),
        "first_followthrough": ("first_scheduled_3h", "followthrough_to_next_lead"),
        "second_intervention": ("second_lead",),
        "second_normal_recovery": ("second_regular_recovery",),
        "second_followthrough": ("second_scheduled_3h", "followthrough_to_third_lead"),
        "final_recovery_occupied_followthrough_unobserved": ("third_lead", "third_regular_recovery"),
        "all": ("all",),
    }

    def window(phases, names):
        rows = [phases[n] for n in names]
        terms = {k: math.fsum(p["weighted_loss_components"][k]*p["steps"] for p in rows)
                 for k in COMPONENTS}
        return {
            "steps": sum(p["steps"] for p in rows),
            "weighted_loss_component_sums": terms,
            "loss_sum": math.fsum(terms.values()),
            "gas_boiler_kwh": math.fsum(p["simulator_energy_kwh"]["gas_boiler"] for p in rows),
            "electric_kwh": math.fsum(p["simulator_energy_kwh"]["electric_total"] for p in rows),
            "simulator_coil_net_kwh": math.fsum(p["modeled_coil_net_kwh"] for p in rows),
            "peak_occupied_comfort_gap_k": max(p["occupied_constraints"]["max_occupied_comfort_gap_k"]
                                              for p in rows),
            "occupied_no_airflow_steps": sum(p["occupied_constraints"]["occupied_no_airflow_steps"]
                                             for p in rows),
        }

    cases = {}
    for case, arms in receipt["cases"].items():
        primary = receipt["target_diagnostic_arm"]
        reference = "p23" if primary == "candidate" else "p20"
        comp = receipt["comparisons"][case][f"{primary}_minus_{reference}"]
        first = arms["p20"]
        protocol = {k: first[k] for k in PAIR_KEYS if k != "case"}
        cases[case] = {
            "protocol": protocol,
            "compared_arm": primary,
            "reference_arm": reference,
            "comparison": {k: comp[k] for k in (
                "loss_fraction_reduction", "first_changed_tick", "changed_tick_count",
                "occupancy_edge_diagnostics", "terminal_shortfall_less_than_gas_saved",
                "terminal_gas_saving_less_thermal_shortfall_kwh",
            )},
            "inventory_delta_boundaries": {str(t): comp["boundaries"][str(t)]
                                           for t in (272, 276, 288, 560, 564, 576, 848, 864)},
            "runs": {
                arm: {
                    "score": score(row),
                    "modified_steps_vs_nominal_v23": row["modified_steps"],
                    "receipt_sha256": row["individual_receipt_sha256"],
                    "commands_sha256": row["phases"]["all"]["actions_sha256"],
                    "candidate_source_sha256": row["candidate_source_sha256"],
                    "recovery_counts": row["recovery_counts"],
                    "recovery_request_count": len(row["recovery_requests"]),
                    "first_twelve_recovery_requests": row["recovery_requests"][:12],
                    "windows": {name: window(row["phases"], names) for name, names in windows.items()},
                }
                for arm, row in arms.items()
            },
        }
    p20, p23 = (receipt["scores"][k] for k in ("p20", "p23"))
    target = .85*p20["loss"]
    ec23 = p23["energy"] + p23["carbon"]
    return {
        **{k: v for k, v in receipt.items() if k not in ("cases", "comparisons")},
        "window_sums_note": "Window weighted components are sums over five-minute score intervals, not average loss; score fields are episode means.",
        "timing_note": "Command and solve are labeled by tick. RewardInfo's encoded window starts at the advanced simulator clock and ends five minutes later; its trailing Z does not timezone-convert the naive scenario clock.",
        "development_target_arithmetic": {
            "p20_times_0_85": target,
            "p23_weighted_energy_carbon": ec23,
            "p23_relative_loss_reduction": 1. - p23["loss"]/p20["loss"],
            "minimum_fractional_reduction_in_p23_energy_carbon_even_with_zero_discomfort":
                max(0., 1. - target/ec23),
            "fractional_reduction_in_p23_energy_carbon_at_p23_discomfort":
                max(0., 1. - (target-p23["comfort"])/ec23),
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-candidates", action="store_true")
    parser.add_argument("--candidate-suffix", default="candidate")
    parser.add_argument("--compact", action="store_true", help="Write publication evidence rather than all paired phase data")
    args = parser.parse_args()
    if not args.candidate_suffix or any(not (c.isascii() and (c.isalnum() or c in "-_"))
                                        for c in args.candidate_suffix):
        parser.error("--candidate-suffix must be an identifier, not a path")
    res = build(args.runs, include_candidates=args.include_candidates,
                candidate_suffix=args.candidate_suffix)
    if args.compact:
        res = publication(res)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(res, file, allow_nan=False, sort_keys=True,
                  **({"separators": (",", ":")} if args.compact else {"indent": 2}))
        file.write("\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("cases", "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
