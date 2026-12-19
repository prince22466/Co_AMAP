"""Preregistered paired B7/B2 heat-demand development diagnostics."""
import argparse
import json
from pathlib import Path
from statistics import fmean

CASES={"b7":"building_train_7/fairbanks_7","b2":"building_train_2/fairbanks_2"}
MODELS=("p20","p23","demand")
PHASES=("intervention","follow_through","all")
def diff(a,b):
    return {k:a[k]-v if a[k] is not None and v is not None else None for k,v in b.items()}

def read(folder,meter,tag,arm):
    path=folder/f"eval-{meter}-{tag}-{arm}.log"
    row=json.loads(next(x for x in reversed(path.read_text().splitlines()) if x.startswith("{")))
    if row["arm"]!=arm or row["meter"]!=meter or row["scenario"]!=CASES[tag] or row["steps"]!=720:
        raise ValueError(f"Unexpected rollout arm for {tag}/{arm}")
    if row["terminated"] or row["truncated"]:
        raise ValueError(f"Unexpected trajectory status for {tag}/{arm}")
    return row

def compare(c,b):
    out={}
    for phase in c["phases"]:
        x,y=c["phases"][phase],b["phases"][phase]
        cx,bx=c["actual_plant_phases"][phase],b["actual_plant_phases"][phase]
        out[phase]={"score_sum":x["score_sum"]-y["score_sum"],
                    "weighted_components":diff(x["weighted_loss_components"],y["weighted_loss_components"]),
                    "meter_energy_kwh":diff(x["simulator_energy_kwh"],y["simulator_energy_kwh"]),
                    "actual_plant":diff(cx,bx),
                    "occupied_constraints":diff(x["occupied_constraints"],y["occupied_constraints"])}
    out["thermal_inventory_kwh_above_294k_delta_by_boundary"]={
        step:diff(bound["thermal_inventory_above_294k"], b["plant_boundary"][step]["thermal_inventory_above_294k"])
        for step,bound in c["plant_boundary"].items()
    }
    out["room_temperature_metrics_delta_by_boundary"]={
        step:diff(bound,b["terminal_and_boundary"][step]) for step,bound in c["terminal_and_boundary"].items()
    }
    for key in ("score_sum","gas","coil"):
        def metric(name):
            p=out[name]
            return (p["score_sum"] if key=="score_sum" else p["meter_energy_kwh"]["gas_boiler"]
                    if key=="gas" else p["actual_plant"]["room_applied_vav_coil_net_reheat_kwh"])
        saved=-metric("intervention")
        rebound=metric("follow_through")
        out[f"{key}_followthrough_payback_fraction"]=rebound/saved if saved>0 else None
    return out

def validate(runs):
    p20,p23,c=(runs[n] for n in MODELS)
    for k in ("scenario","scenario_seed","steps","simulator_seeds","config_sha256","runtime_and_controller_fingerprint",
              "meter","phase_ranges_inclusive","plan_steps_inclusive"):
        if not p20[k]==p23[k]==c[k]:
            raise ValueError(f"Unmatched scenario, inputs or seeds for {k}")
    for k in ("phases","actual_plant_phases","actions_sha256"):
        if p23[k]["before"]!=c[k]["before"]:
            raise ValueError(f"Pre-window behavior differs in {k}")
    if p23["plant_boundary"]["288"]!=c["plant_boundary"]["288"]:
        raise ValueError("Pre-window thermal inventory differs")
    if not c["applied_steps"] and p23["actions_sha256"]!=c["actions_sha256"]:
        raise ValueError("Action hash differs with no applications recorded")
    for pos in c["applied_steps"]:
        if not c["plan_steps_inclusive"][0]<=pos<=c["plan_steps_inclusive"][1]:
            raise ValueError(f"Applied outside frozen development window: {pos}")

def target(scores, ref):
    return {"loss_at_least_15_percent_lower":ref["loss"]>0 and scores["loss"]<=.85*ref["loss"],
            "energy_lower":scores["energy"]<ref["energy"],
            "carbon_lower":scores["carbon"]<ref["carbon"],
            "discomfort_no_higher":scores["comfort"]<=ref["comfort"]}

def arm_score(row):
    return {"loss":row["mean_loss"],**row["loss_components"]}

def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--logs",type=Path,required=True)
    args.add_argument("--meter",choices=("stock","measured-meter"),default="stock")
    args.add_argument("--out",type=Path,required=True)
    a=args.parse_args()
    cases={}
    for tag in CASES:
        arms={m:read(a.logs,a.meter,tag,m) for m in MODELS}
        validate(arms)
        comparisons={r:compare(arms["demand"],arms[r]) for r in ("p20","p23")}
        p23=comparisons["p23"]["all"]
        dips=comparisons["p23"]["thermal_inventory_kwh_above_294k_delta_by_boundary"][str(arms["demand"]["steps"])]
        gas_saved=-p23["meter_energy_kwh"]["gas_boiler"]
        thermal_deficit=sum(max(0.,-dips[k]) for k in ("cvs","interior_mass","tank"))
        checks={"applied":bool(arms["demand"]["applied_steps"]),
                "total_loss_lower":p23["score_sum"]<0,
                "modeled_room_coil_lower":p23["actual_plant"]["room_applied_vav_coil_net_reheat_kwh"]<0,
                "modeled_gas_lower":gas_saved>0,
                "weighted_energy_lower":p23["weighted_components"]["energy"]<0,
                "weighted_carbon_lower":p23["weighted_components"]["carbon"]<0,
                "weighted_discomfort_no_higher":p23["weighted_components"]["comfort"]<=0,
                "terminal_storage_deficit_less_than_gas_saved":gas_saved>0 and thermal_deficit<gas_saved}
        cases[tag]={"rows":arms,"comparisons":comparisons,
                    "p23_physical_screen":checks,
                    "conservative_sum_of_terminal_inventory_shortfalls_kwh":thermal_deficit,
                    "p20_threshold_diagnostic_only":target(arm_score(arms["demand"]),arm_score(arms["p20"]))}
    scores={m:{k:fmean(arm_score(d["rows"][m])[k] for d in cases.values())
               for k in ("loss","energy","carbon","comfort")} for m in MODELS}
    out={"status":"development-only two-building 720-step one-seed diagnostic; not proof of heldout promotion",
         "meter":a.meter,"case_weighting":"equal weight per building",
         "note":"replay counter reads actual simulator coils and thermal inventory; modeled gas/electric kWh are not normalized loss or physical measurements",
         "stock_screen_positive_both_buildings":a.meter=="stock" and all(all(x["p23_physical_screen"].values()) for x in cases.values()),
         "p20_threshold_diagnostic_only":target(scores["demand"],scores["p20"]),
         "meets_promotion_target":False,"scores":scores,"cases":cases}
    text=json.dumps(out,indent=2,allow_nan=False)+"\n"
    if any(v in text for v in ("/tmp/","/home/","/workspace/")):
        raise ValueError("Private local path in receipt")
    with a.out.open("x",encoding="utf-8") as f:
        f.write(text)
    print(json.dumps({k:v for k,v in out.items() if k!="cases"},indent=2))
    for k,v in cases.items():
        print(k,{m:r["mean_loss"] for m,r in v["rows"].items()},v["p23_physical_screen"])

if __name__=="__main__":
    main()

