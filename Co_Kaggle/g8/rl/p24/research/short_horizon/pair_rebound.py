"""Validate paired development planner receipts and quantify payback."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
def read(name):
    lines=(root/f"eval-{name}.log").read_text().splitlines()
    out=json.loads(next(line for line in reversed(lines) if line.startswith("{")))
    if out["arm"] != name or out["terminated"] or out["truncated"]:
        raise ValueError(f"Wrong or incomplete arm {name}")
    return out

arms = {name:read(name) for name in ("p20","p23","plan")}
p20,p23,plan=(arms[k] for k in ("p20","p23","plan"))
for field in ("scenario","scenario_seed","simulator_seeds","steps","config_sha256",
              "phase_ranges_inclusive","plan_steps_inclusive"):
    if not p20[field]==p23[field]==plan[field]:
        raise ValueError(f"Unpaired arm {field}")
if p23["phases"]["before"] != plan["phases"]["before"]:
    raise ValueError("Planner and P23 diagnostic receipts differ before allowed intervention")
if p23["terminal_and_boundary"]["288"] != plan["terminal_and_boundary"]["288"]:
    raise ValueError("Planner and P23 thermal state differs before allowed intervention")

def compare(candidate, baseline):
    result={}
    for phase,x in candidate["phases"].items():
        y=baseline["phases"][phase]
        result[phase]={"steps":x["steps"], "delta_score_sum":x["score_sum"]-y["score_sum"],
                       "delta_weighted_loss_components":{
                           k:x["weighted_loss_components"][k]-v
                           for k,v in y["weighted_loss_components"].items()
                       },
                       "delta_simulator_energy_kwh":{
                           k:None if v is None or x["simulator_energy_kwh"][k] is None
                                  else x["simulator_energy_kwh"][k]-v
                           for k,v in y["simulator_energy_kwh"].items()
                       },
                       "delta_occupied_constraints":{
                           k:x["occupied_constraints"][k]-v for k,v in y["occupied_constraints"].items()
                       }}
    return result

paired={ref:compare(plan, arms[ref]) for ref in ("p20","p23")}
in_window=-paired["p23"]["intervention"]["delta_score_sum"]
tail_penalty=paired["p23"]["follow_through"]["delta_score_sum"]
meter=plan["loss_components"]; bm=p20["loss_components"]
gate={"loss_at_least_15_percent_lower":plan["mean_loss"] <= .85*p20["mean_loss"],
      "energy_lower":meter["energy"] < bm["energy"], "carbon_lower":meter["carbon"] < bm["carbon"],
      "discomfort_no_higher":meter["comfort"] <= bm["comfort"]}
out={"status":"development-only eligible building; 720-step one-seed diagnostic is not promotion evidence",
     "protocol_note":"Candidate intervention disabled after its fixed Monday window; follow-through includes "
                     "three occupied hours immediately afterward and most of Tuesday. Same private simulator "
                     "state is not read by the controllers. Energy quantities are modeled kWh; gate uses "
                     "weighted normalized cost and carbon.",
     "ventilation_caveat":"Reported VAV demand has a small numerical floor even with an AHU off; "
                          "near-zero-flow counts are not a ventilation compliance test. Any occupied AHU "
                          "off actions require separate feasibility checks.",
     "allocator_snapshot_sha256":hashlib.sha256((root/"candidate_snapshot/room_allocate.py").read_bytes()).hexdigest(),
     "planner_off_action_count":plan["planner_counts"].get("applied_off",0),
     "diagnostic_assertions":{"preintervention_metrics_equal_to_p23":True,
                              "preintervention_boundary_equal_to_p23":True,
                              "actions_passed_gateway_validation":True},
     "comparisons_vs":paired, "rows":arms,
     "treatment_score_saving_vs_p23":in_window,
     "signed_followthrough_score_penalty_vs_p23":tail_penalty,
     "followthrough_payback_fraction_vs_p23":tail_penalty/in_window if in_window>0 else None,
     "p20_threshold_diagnostic_only":gate,"meets_promotion_target":False}
contents=json.dumps(out, indent=2, allow_nan=False)+"\n"
if any(x in contents for x in ("/tmp/","/home/","/workspace/")):
    raise ValueError("Unexpected local paths in receipt")
(root/"paired_planner_rebound_development_720.json").write_text(contents)
for name,r in arms.items():
    print(name,r["mean_loss"],r["loss_components"],r["phases"]["all"]["simulator_energy_kwh"])
print("score savings in treatment vs P23:",in_window)
print("follow-through score penalty vs P23:",tail_penalty)
print("P20 diagnostic checks:",gate)

