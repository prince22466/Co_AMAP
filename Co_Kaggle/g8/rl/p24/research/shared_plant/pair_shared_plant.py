"""Pair the shared-plant prototype against frozen controls and check rebound."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--logs",type=Path,required=True,help="Directory containing eval-p20/p23/shared.log")
parser.add_argument("--prior-rebound",type=Path,required=True,help="Pinned prior 720-step paired planner receipt")
parser.add_argument("--out",type=Path,required=True,help="New paired receipt output")
args=parser.parse_args()
root=args.logs
past=json.loads(args.prior_rebound.read_text())["rows"]
def read(name):
    lines=(root/f"eval-{name}.log").read_text().splitlines()
    out=json.loads(next(line for line in reversed(lines) if line.startswith("{")))
    if out["arm"]!=name or out["terminated"] or out["truncated"]:
        raise ValueError(f"Wrong or incomplete arm {name}")
    return out

arms={k:read(k) for k in ("p20","p23","shared")}
base,ctrl,trial=(arms[k] for k in ("p20","p23","shared"))
pair_keys=("scenario","scenario_seed","simulator_seeds","steps","config_sha256","phase_ranges_inclusive","plan_steps_inclusive")
for field in pair_keys:
    if not(base[field]==ctrl[field]==trial[field]):
        raise ValueError(f"Unmatched rows for {field}")
for name in ("p20","p23"):
    for field in (*pair_keys,"mean_loss","loss_components","phases","terminal_and_boundary"):
        if arms[name][field]!=past[name][field]:
            raise ValueError(f"Instrumented {name} did not match previous uninstrumented {field}")
prior_keys=("actions_sha256","phases","actual_plant_phases")
for field in prior_keys:
    if ctrl[field]["before"]!=trial[field]["before"]:
        raise ValueError(f"Trial changed pre-intervention {field}")
if ctrl["plant_boundary"]["288"]!=trial["plant_boundary"]["288"]:
    raise ValueError("Trial changed the pre-intervention thermal inventory")
if not trial["applied_steps"] and ctrl["actions_sha256"]!=trial["actions_sha256"]:
    raise ValueError("Actions changed without an applied intervention receipt")

def diffs(x,y,keys=None):
    if keys is None:
        keys=x.keys()
    return {k:x[k]-y[k] if x[k] is not None and y[k] is not None else None for k in keys}

def compare(reference):
    dif={
        phase:{
            "score_sum_delta":x["score_sum"]-y["score_sum"],
            "weighted_loss_components_delta":diffs(x["weighted_loss_components"],y["weighted_loss_components"]),
            "simulator_energy_kwh_delta":diffs(x["simulator_energy_kwh"],y["simulator_energy_kwh"]),
            "occupied_constraints_delta":diffs(x["occupied_constraints"],y["occupied_constraints"]),
            "actual_plant_delta":diffs(trial["actual_plant_phases"][phase],reference["actual_plant_phases"][phase]),
        }
        for phase,x in trial["phases"].items()
        for y in (reference["phases"][phase],)
    }
    bound={}
    for step,xx in trial["plant_boundary"].items():
        yy=reference["plant_boundary"][step]
        control=xx["thermal_inventory_above_294k"]
        other=yy["thermal_inventory_above_294k"]
        bound[step]={"inventory_delta_kwh":diffs(control,other,("cvs","interior_mass","tank")),
                     "tank_temperature_delta_k":xx["actual_cached_tank_temperature_k"]-yy["actual_cached_tank_temperature_k"],
                     "room_temperature_metrics_delta":diffs(trial["terminal_and_boundary"][step],reference["terminal_and_boundary"][step])
                         if step in trial["terminal_and_boundary"] else None}
    return {"loss_reduction":1.0-trial["mean_loss"]/reference["mean_loss"],
            "phase_deltas":dif,"boundary_deltas":bound}

comparisons={name:compare(arms[name]) for name in ("p20","p23")}
c23=comparisons["p23"]["phase_deltas"]
saving=-c23["intervention"]["score_sum_delta"]
penalty=c23["follow_through"]["score_sum_delta"]
x=trial["loss_components"]; y=base["loss_components"]
criteria={"loss_at_least_15_percent_lower":trial["mean_loss"]<=0.85*base["mean_loss"],
          "energy_lower":x["energy"]<y["energy"],
          "carbon_lower":x["carbon"]<y["carbon"],
          "discomfort_no_higher":x["comfort"]<=y["comfort"]}
out={"status":"development-only shared-plant replay, no promotion claim",
     "protocol_note":"Identical scenario, seeds and 720 capped steps. Shared-plant intervention only inside "
                     "the fixed Monday window; remaining evaluation uses inherited dispatch and follows "
                     "the altered thermal state instead of resetting it. Score components are weighted "
                     "normalized values, not the modeled kWh meter readings.",
     "diagnostic_assertions":{"instrumented_baselines_exact_prior_score_and_phase_parity":True,
                              "preintervention_action_hash_equal_to_p23":True,
                              "preintervention_plant_receipt_equal_to_p23":True},
     "comparisons_vs":comparisons,"rows":arms,
     "treatment_score_saving_vs_p23":saving,"signed_followthrough_score_penalty_vs_p23":penalty,
     "followthrough_payback_fraction_vs_p23":penalty/saving if saving>0 else None,
     "p20_threshold_diagnostic_only":criteria,"meets_promotion_target":False}
blob=json.dumps(out,indent=2,allow_nan=False)+"\n"
if any(x in blob for x in ("/tmp/","/home/","/workspace/")):
    raise ValueError("Unexpected local paths")
with args.out.open("x",encoding="utf-8") as file:
    file.write(blob)
for k,r in arms.items():
    print(k, r["mean_loss"], r["loss_components"],r["phases"]["all"]["simulator_energy_kwh"],
          r["actual_plant_phases"]["all"],r["counters"],r["applied_steps"])
print("score savings in treatment vs P23:",saving)
print("follow-through score penalty vs P23:",penalty)
print("P20 diagnostic checks:",criteria)

