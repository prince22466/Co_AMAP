"""Offline first-morning rank, thermal response and regret audit (development only)."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

STEP_MINUTES = 5
HEAT_K = 294.0
COOL_K = 297.0
AIR_DENSITY = 1.2
AIR_CP = 1006.0
ROOM_AIR_CP = 1005.0
CV_VOLUME_M3 = .20 ** 2 * 3.0


def area_from_zone_map(path, vav_ids, reported_area):
    zone_map = np.load(path, allow_pickle=False)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (zone_map == 0).astype(np.uint8), connectivity=4
    )
    ids = [int(name.removeprefix("VAV_")) for name in vav_ids]
    if sorted(ids) != list(range(1, count)):
        raise ValueError("Cannot join every VAV to a unique zone-map component")
    area = stats[ids, cv2.CC_STAT_AREA]
    if not np.array_equal(area, reported_area):
        raise ValueError("Participant-facing zone map does not match traced areas")
    return area


def weighted_comfort_by_room(post, occupancy):
    # Local B2/B7 constants: [294,297] K, knee 5 K, min productivity 0,
    # comfort weight 0.6. Occupancy is used only to score the audit.
    severity = np.maximum.reduce((np.zeros_like(post), HEAT_K - post, post - COOL_K)) / 5.0
    shortfall = np.where(severity <= 1.0, severity, 1.0 + (severity - 1.0) ** 2)
    people = occupancy.sum(axis=1, keepdims=True)
    return np.divide(.6 * shortfall * occupancy, people, where=people > 0.0,
                     out=np.zeros_like(shortfall))


def repeat_rate_minutes(deficit, rate):
    if deficit <= 0.0:
        return 0
    return None if rate <= 0.0 else STEP_MINUTES * int(np.ceil(deficit / rate))


def share(loss, indices):
    return float(loss[indices].sum() / loss.sum()) if loss.sum() > 0.0 else None

def audit(trace, zone_map, *, first_score_step=288):
    data = np.load(trace, allow_pickle=False)
    with data as src:
        meta = json.loads(str(src["metadata"]))
        pre, post, occupancy = (src[k] for k in ("pre", "post", "occupancy"))
        flow, coil_w, supply_k, _ = src["plant"].transpose(2, 0, 1)
        air_handlers, outdoor, rewards = (src[k] for k in ("ahus", "outside", "rewards"))
    # 1-based scoring step 288 is the 05:55->06:00 solve. At 04:40 action
    # 273, the VAV reports the pre-solve sensor captured at action 272.
    deadline = first_score_step - 1
    start = first_score_step - 12
    decision = start - 4
    obs = decision - 1
    if not 12 <= start <= deadline < len(pre) or not 0 <= obs < decision < start:
        raise ValueError("Requested first morning is outside trace")
    vav_ids = meta["vav_ids"]
    area = area_from_zone_map(zone_map, vav_ids, meta["room_area"])
    raw = np.maximum(0.0, HEAT_K - pre[obs])
    simple = raw * area
    order = np.argsort(-simple, kind="stable")
    rank = np.argsort(order) + 1
    cold_rank = np.argsort(np.argsort(-raw, kind="stable")) + 1
    actual = np.argsort(post[deadline], kind="stable")
    four = order[:4]
    preheat = slice(start, deadline + 1)
    late = slice(deadline - 3, deadline + 1)
    early = slice(decision, start)
    last_hour_before_preheat = slice(start - 12, start)
    kwh = 1000. * 60. / STEP_MINUTES
    delta = post - pre
    room_net_kwh = (coil_w + AIR_DENSITY * AIR_CP * flow * (supply_k - post)) / kwh
    weighted = weighted_comfort_by_room(post, occupancy)
    if abs(weighted.sum() / len(post) - meta["row"]["loss_components"]["comfort"]) > 1e-8:
        raise ValueError("Did not reconstruct this trace's comfort component")
    first_hour = weighted[deadline:deadline + 12].sum(axis=0)
    room_loss = weighted[deadline:].sum(axis=0)

    def room(i):
        j = meta["ahu_ids"].index(meta["room_ahu"][i])
        neighbors = np.asarray(meta["room_ahu"]) == meta["room_ahu"][i]
        neighbors[i] = False
        early_pressure = air_handlers[early, j, 1]
        neighbor_floor = (
            np.sqrt(early_pressure[:, None] / np.asarray(meta["design_pa"])[neighbors])
            * np.asarray(meta["design_flow"])[neighbors] * np.asarray(meta["damper_floor"])[neighbors]
        )
        neighbor_spare = np.where(early_pressure[:, None] > 0.0,
                                 np.maximum(0.0, flow[early, :][:, neighbors] - neighbor_floor), 0.0)
        early_air = AIR_DENSITY * AIR_CP * flow[early, i]
        early_discharge = supply_k[early, i] + np.divide(
            coil_w[early, i], early_air, out=np.zeros_like(early_air), where=early_air > 0.0
        )
        loss = max(0.0, HEAT_K - post[deadline, i])
        cap = AIR_DENSITY * AIR_CP * flow[deadline, i] * (
            meta["discharge"][i] - supply_k[deadline, i]
        )
        peak = float(delta[preheat, i].max())
        tail = float(delta[late, i].mean())
        repeat_tail = repeat_rate_minutes(loss, tail)
        hits = np.flatnonzero(post[deadline:, i] >= HEAT_K)
        return {
            "vav": vav_ids[i], "ahu": meta["room_ahu"][i], "cells": int(area[i]),
            "observed_at_decision_k": float(pre[obs, i]),
            "cold_only_rank": int(cold_rank[i]), "area_times_deficit_rank": int(rank[i]),
            "at_deadline_k": float(post[deadline, i]), "deadband_deficit_k": loss,
            "stock_minutes_after_deadline_to_heat_floor": (
                int(hits[0]) * STEP_MINUTES if len(hits) else None
            ),
            "preheat_step_change_k": delta[preheat, i].round(5).tolist(),
            "peak_preheat_k_per_step": peak, "mean_last_four_k_per_step": tail,
            "conditional_extra_minutes_at_observed_peak": repeat_rate_minutes(loss, peak),
            "extrapolated_extra_minutes_at_late_rate": repeat_tail,
            "air_only_energy_to_store_deficit_kwh": (
                loss * area[i] * CV_VOLUME_M3 * AIR_DENSITY * ROOM_AIR_CP / 3.6e6
            ),
            "preheat_coil_kwh": float(coil_w[preheat, i].sum() / kwh),
            "preheat_net_room_delivery_kwh_at_postsolve": float(room_net_kwh[preheat, i].sum()),
            "extrapolated_coil_kwh_at_late_rate": (
                float(coil_w[late, i].mean() / kwh * repeat_tail / STEP_MINUTES)
                if repeat_tail is not None else None
            ),
            "ahu_on_steps_in_hour_before_nominal_preheat": int(
                (air_handlers[last_hour_before_preheat, j, 1] > 0.0).sum()
            ),
            "ahu_on_steps_in_20min_early_window": int((air_handlers[early, j, 1] > 0.0).sum()),
            "early_window_stock_room_coil_kwh": float(coil_w[early, i].sum() / kwh),
            "early_window_room_airflow_m3_s": flow[early, i].round(6).tolist(),
            "early_window_room_discharge_k": early_discharge.round(5).tolist(),
            "max_other_room_airflow_above_floors_in_early_window_m3_s": float(neighbor_spare.sum(axis=1).max()),
            "deadline_ahu_pressure_pa": float(air_handlers[deadline, j, 1]),
            "deadline_room_airflow_m3_s": float(flow[deadline, i]),
            "room_design_airflow_m3_s": meta["design_flow"][i],
            "room_design_pressure_pa": meta["design_pa"][i],
            "deadline_coil_fraction_of_discharge_heat_cap": float(coil_w[deadline, i] / cap) if cap > 0.0 else None,
            "occupants_at_deadline_evaluator_only": float(occupancy[deadline, i]),
            "weighted_comfort_first_hour_evaluator_only": float(first_hour[i]),
            "weighted_comfort_total_evaluator_only": float(room_loss[i]),
        }

    return {
        "baseline": meta["row"], "seeds": meta["seeds"], "config_sha256": meta["config_sha256"],
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "zone_map_sha256": hashlib.sha256(zone_map.read_bytes()).hexdigest(),
        "stock_nominal_preheat_first_action_step": start + 1,
        "first_comfort_score_step": first_score_step,
        "first_action_at_comfort_start_step": first_score_step + 1,
        "rank_decision_step": decision + 1, "lagged_sensor_sample_step": obs + 1,
        "room_count": len(vav_ids), "deadline_min_k": float(post[deadline].min()),
        "start_outdoor_k": float(outdoor[start]),
        "stock_20min_early_window_gas_kwh": float(rewards[early, 0].sum() / kwh),
        "stock_20min_early_window_fan_kwh": float(rewards[early, 2].sum() / kwh),
        "nominal_preheat_gas_kwh": float(rewards[preheat, 0].sum() / kwh),
        "nominal_preheat_coil_kwh": float(coil_w[preheat].sum() / kwh),
        "cold_classification_top_four": {
            str(threshold): {
                "true_count": int((post[deadline] < threshold).sum()),
                "top_four_hits": int((post[deadline, four] < threshold).sum()),
                "top_four_false_positives": int((post[deadline, four] >= threshold).sum()),
            }
            for threshold in (292., HEAT_K)
        },
        "top_four_ranked_vavs": [vav_ids[i] for i in four],
        "four_coldest_vavs": [vav_ids[i] for i in actual[:4]],
        "four_coldest_share_weighted_comfort_whole_trace": share(room_loss, actual[:4]),
        "four_coldest_share_weighted_comfort_first_hour": share(first_hour, actual[:4]),
        "ranked_top_four_on_early_active_ahu_share_weighted_comfort": share(room_loss, [
            i for i in four if (air_handlers[early, meta["ahu_ids"].index(meta["room_ahu"][i]), 1] > 0.0).all()
        ]),
        "room_detail": [room(i) for i in dict.fromkeys([*actual[:4], *four])],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, metavar=("TRACE", "ZONE_MAP"), action="append", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = {
        "scope": "Two stock P23 development traces, one seed each, not unseen buildings or candidate rollouts.",
        "schedule": "Fixed B2/B7 metadata: weekday 06:00 scheduled comfort, 60 min lookahead. Calendar/holiday/timezone need verification when transferred. No future occupancy is used by the rank.",
        "indexing": "One-based steps. Controller temperature has one action of VAV delay; post-solve temperatures and actual occupancy at the deadline are evaluator-only.",
        "interpretation": "Area times lagged temperature deficit is a rank, not an activation condition. 2 K severe deficit and top four are exploratory development summaries. Reported minutes are conditional extrapolations, not a physical minimum across actions; air-only storage is neither boiler energy nor incremental cost. A discharge-cap hit does not demonstrate global air or plant saturation.",
        "cases": [audit(trace, zone) for trace, zone in args.case],
    }
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
