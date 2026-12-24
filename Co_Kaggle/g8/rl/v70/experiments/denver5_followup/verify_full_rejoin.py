"""Independently verify the 8,640-row reopened Denver rejoin complete receipt."""
from pathlib import Path
import csv,gzip,hashlib,json,math,sys
from statistics import mean

PIN="69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1"

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())

def verify(corrected, native):
    r=load(corrected/"receipt.json");b=load(native/"receipt.json")
    with gzip.open(corrected/"trace.jsonl.gz","rt") as f:actual=[json.loads(line) for line in f]
    with gzip.open(native/"trace.csv.gz","rt") as f:baseline=list(csv.DictReader(f))
    commands=load(corrected/"actions.json")
    assert len(actual)==len(baseline)==len(commands)==r["steps"]==b["steps"]==8640
    assert r["notebook_sha"]==PIN and b["source_sha256"]=="88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e"
    assert b["shadow_67"]["all_steps_exact"] and b["shadow_67"]["first_mismatch_zero_based"] is None
    assert r["cmp_receipt_sha"]==sha(native/"receipt.json")
    assert r["occ"]==b["occupancy_and_time_sha256"] and r["start"]==b["start"] and r["end"]==b["end"]
    assert hashlib.sha256("".join(commands).encode()).hexdigest()==r["actions"]
    act_matches=score_matches=exact_comfort=0
    for i,(x,y,command) in enumerate(zip(actual,baseline,commands,strict=True)):
        assert x["step"]==int(y["step"])==i and x["stamp"]==y["utc_end"]
        assert bool(x["opening"])==bool(int(y["opening_hour"]))
        match=command==y["action_sha256"];assert match==x["native_action_match"];act_matches+=match
        score_matches+=all(v==float(y[k]) for v,k in zip(x["weighted_parts"],("comfort","energy","carbon")))
        safety=[float(y[k]) for k in ("cold","hot","worst_cold_K","worst_hot_K")]
        assert x["rooms"]==safety and x["weighted_parts"][0]==float(y["comfort"])
        exact_comfort+=1
        assert x["actual_service_gap_steps"]==x["unverified_gap_steps"]==x["inverse_compensation_steps"]==0
    assert act_matches==r["original_action_matches"]==6961
    assert score_matches==r["baseline_reward_matches"]==7161
    assert exact_comfort==8640
    for period,selected in [("whole",actual),("opening",[x for x in actual if x["opening"]])]:
        tail=[sum(x["rooms"][i] for x in selected) for i in (0,1)]+[max([0.]+[x["rooms"][i] for x in selected]) for i in (2,3)]
        assert tail==r["tail"][period]
        native_period=b["room_safety"]["all" if period=="whole" else "opening_hour"]
        assert tail==[native_period[k] for k in ("cold","hot","worst_cold_K","worst_hot_K")]
    assert r["occupied_roomsteps"]==b["room_safety"]["all"]["occupied_room_steps"]
    assert set(r["by_room"])==set(b["by_room"])
    assert all(r["by_room"][name]==row[1:] for name,row in b["by_room"].items())
    comp=[mean(x["weighted_parts"][j] for x in actual) for j in range(3)]
    assert all(math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12) for x,y in zip(comp,r["weighted_parts"]))
    assert math.isclose(sum(comp),r["loss"],rel_tol=1e-10,abs_tol=1e-12)
    native_term=load(native/"terminal.json")
    assert r["initial_inventory"]==native_term["start"]["sensible_inventory_kwh_above_294K"]
    assert r["end_inventory"]==native_term["end"]["sensible_inventory_kwh_above_294K"]
    assert r["meters"]["electric_total"]==b["kwh"]["electric_total"]
    assert r["meters"]["gas_boiler"]<b["kwh"]["gas_boiler"]
    assert r["actual_service_gap_steps"]==r["unverified_gap_steps"]==r["inverse_compensation_steps"]==0
    assert all(x["tank_at_first_service"]==x["reference_at_first_service"] for x in r["afterhold_evidence"])
    return {"candidate_sha256":PIN,"all_8640_timestamps_and_native_action_flags_reconciled":True,
            "all_8640_per_step_weighted_discomfort_and_aggregate_room_tails_exact_native":True,
            "all_full_horizon_individual_room_peaks_counts_exact_native":True,
            "global_opening_gate_exact_native":True,"active_unverified_inverse_steps":0,
            "terminal_inventory_exact_native":True,"native_action_matches":act_matches,
            "native_reward_matches":score_matches,"loss_reduction_vs_native":1-r["loss"]/b["loss"],
            "gas_savings_kwh":b["kwh"]["gas_boiler"]-r["meters"]["gas_boiler"],
            "raw_trace_sha256":sha(corrected/"trace.jsonl.gz"),
            "scope":"Exposed complete Denver5 diagnostic only; not independent acceptance."}

if __name__=="__main__":
    print(json.dumps(verify(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
