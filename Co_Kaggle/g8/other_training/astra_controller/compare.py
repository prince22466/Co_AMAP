"""Compare complete matched physical runs; check scope and preserve tradeoffs."""
import argparse, json, math
from pathlib import Path


def compare(baseline, candidate, allow_prefix=False):
    for field in ("case", "seed", "target_steps", "completed_steps", "reward_feedback",
                  "occupancy_normalization"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"unmatched {field}")
    if baseline["mode"] != "baseline" or candidate["mode"] != "astra":
        raise ValueError("expected baseline then Astra-bridge records")
    if baseline["status"] != "complete" or candidate["status"] != "complete":
        raise ValueError("incomplete run")
    if (baseline["reward_feedback"] or baseline["completed_steps"] != 8640) and not allow_prefix:
        raise ValueError("not a competition-observation-only full episode; use --allow-research")
    if (baseline["completed_steps"] != baseline["target_steps"]
            or baseline["fallback_actions"] or candidate["fallback_actions"]):
        raise ValueError("missing decisions or fallback contamination")
    labels = ["energy","carbon","discomfort"]
    old,new = baseline["mean_weighted_energy_carbon_discomfort"],candidate["mean_weighted_energy_carbon_discomfort"]
    if len(old)!=3 or len(new)!=3 or not all(math.isfinite(x) and x >= 0 for x in old+new):
        raise ValueError("invalid cost data")
    values = {label:{"v76":a,"astra_bridge":b,"delta":b-a,
                      "change_pct":100*(b-a)/a if a else None}
              for label,a,b in zip(labels+["total"],old+[sum(old)],new+[sum(new)])}
    return {"case":baseline["case"],"steps":baseline["completed_steps"],
            "reward_feedback":baseline["reward_feedback"],"metrics":values,
            "worst_room_excursion_K":{"v76":baseline["max_occupied_excursion_K"],"astra_bridge":candidate["max_occupied_excursion_K"]},
            "candidate_is_better_without_increasing_any_cost":sum(new)<sum(old) and all(b<=a for a,b in zip(old,new)) and candidate["max_occupied_excursion_K"]<=baseline["max_occupied_excursion_K"],
            "qualification":"one matched development scenario only; model provenance must be recorded independently"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("baseline",type=Path);p.add_argument("candidate",type=Path);p.add_argument("--allow-research",action="store_true");a=p.parse_args()
    print(json.dumps(compare(json.loads(a.baseline.read_text()),json.loads(a.candidate.read_text()),a.allow_research),indent=2,allow_nan=False))
