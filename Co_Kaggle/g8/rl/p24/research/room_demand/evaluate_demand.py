"""Evaluator-only heat-demand reduction replay with heat balance and rebound."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

from Co_Kaggle.g8.rl.common.residual_rollout import rollout_residual
from Co_Kaggle.g8.rl.common.simulator import default_data_root
from Co_Kaggle.g8.rl.p10.checkpoint import load_policy as load_p10
from Co_Kaggle.g8.rl.p10.evaluate import manifest
from Co_Kaggle.g8.rl.p12.evaluate import simulator_seeds, plant_mode
from Co_Kaggle.g8.rl.p20.checkpoint import load_policy as load_p20
from Co_Kaggle.g8.rl.p23.checkpoint import load_policy as load_p23
from Co_Kaggle.g8.rl.p24.benchmark import fingerprint

from ..shared_plant.evaluate_shared_plant import SharedPlantMeter, Traced
from ..shared_plant.replay_support import PLAN, SEED, STEPS, sha

CASES = ("building_train_7/fairbanks_7", "building_train_2/fairbanks_2")


def run_fingerprint(root, item, cfg):
    stamps=fingerprint(root,[item],{item["scenario"]:cfg})
    return hashlib.sha256(json.dumps(stamps,sort_keys=True).encode()).hexdigest()

def resolve_candidate_sources(snapshot, actor_name):
    """Use a frozen snapshot or the research package's adjacent shared plant."""
    here=Path(__file__).resolve().parent
    actor_dir=snapshot.resolve() if snapshot else here
    shared_dir=here.parent/"shared_plant"
    actor_module,_=actor_name.split(":",1)
    names=(actor_module+".py","joint_plant.py")
    sources={name:actor_dir/name for name in names}
    if not snapshot and not sources["joint_plant.py"].is_file():
        sources["joint_plant.py"]=shared_dir/"joint_plant.py"
    if actor_module!="demand_policy" and (actor_dir/"demand_policy.py").is_file():
        sources["demand_policy.py"]=actor_dir/"demand_policy.py"
    if not all(path.is_file() for path in sources.values()):
        raise ValueError(f"Missing candidate source file(s): {[n for n,p in sources.items() if not p.is_file()]}")
    sys.path.insert(0,str(shared_dir))
    sys.path.insert(0,str(actor_dir))
    return sources


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("p20","p23","demand"),required=True)
    parser.add_argument("--case",choices=CASES,required=True)
    parser.add_argument("--meter",choices=("stock","measured-meter"),default="stock")
    parser.add_argument("--snapshot",type=Path)
    parser.add_argument("--actor",default="demand_policy:HeatDemandTrim")
    parser.add_argument("--counter-attr",default="planner_counts")
    parser.add_argument("--apply-key",default="applied")
    args=parser.parse_args()
    root=default_data_root()
    item=next(c for c in manifest() if c["scenario"]==args.case and c["source"]=="shipped")
    cfg=root/"smart_buildings/training_scenarios"/args.case/"config.gin"
    source_digests={}
    if args.arm=="p20":
        actor=load_p20()
    elif args.arm=="p23":
        actor=load_p23()
    else:
        sources=resolve_candidate_sources(args.snapshot,args.actor)
        source_digests={key:sha(p) for key,p in sources.items()}
        for name,path in sources.items():
            found=importlib.import_module(path.stem)
            if Path(found.__file__).resolve()!=path.resolve():
                raise ValueError(f"Imported the wrong candidate source module: {name}")
        module,name=args.actor.split(":",1)
        actor=getattr(importlib.import_module(module),name)(load_p10().parent,enabled=True,active_step_range=PLAN)
    stamp=run_fingerprint(root,item,cfg)
    tr=Traced(actor,args.counter_attr,args.apply_key)
    ev=SharedPlantMeter(tr)
    print("START",args.arm,args.case,STEPS,PLAN,args.meter,flush=True)
    with plant_mode(root,args.meter) as hits, simulator_seeds(root,SEED) as seeds:
        from smart_buildings.smart_control.simulator.simulator_flexible_floor_plan import SimulatorFlexibleGeometries as Sim
        from smart_buildings.smart_control.simulator.vav import Vav
        k="_calculate_return_water_temperature_from_reheat"
        with (patch.object(Sim,"execute_step_sim",ev.hook_solve(Sim.execute_step_sim)),
              patch.object(Vav,"compute_reheat_energy_rate",ev.hook_reheat(Vav.compute_reheat_energy_rate)),
              patch.object(Sim,k,ev.hook_return(getattr(Sim,k)))):
            row=rollout_residual((root,args.case,STEPS,item["seed"],tr),config_path=cfg,observe_reward=ev.observe)
    if row["terminated"] or row["truncated"]:
        raise ValueError("Unexpected episode status on prefix")
    if args.meter!="stock" and not hits:
        raise ValueError("Measured-meter arm did not exercise the requested boiler mode")
    if run_fingerprint(root,item,cfg)!=stamp:
        raise ValueError("Policy or simulator inputs changed during evaluation")
    if args.arm=="demand":
        if source_digests!={name:sha(path) for name,path in sources.items()}:
            raise ValueError("Snapshot code changed during evaluation")
        if actor.applied_steps!=tr.intervened or tr.counts().get(args.apply_key,0)!=len(tr.intervened):
            raise ValueError("Planner application count/ticks did not match exactly")
    print(json.dumps({**row,"arm":args.arm,"simulator_seeds":seeds,"scenario_seed":item["seed"],
                      "config_sha256":sha(cfg),"runtime_and_controller_fingerprint":stamp,"meter":args.meter,
                      "candidate_source_sha256":source_digests,
                      "plan_steps_inclusive":PLAN,"phase_ranges_inclusive":PHASES,"phases":ev.report(row),
                      "terminal_and_boundary":ev.boundaries,"plant_boundary":ev.boundaries_plant,
                      "actual_plant_phases":ev.report_detail(),
                      "counters":tr.counts(),"applied_steps":tr.intervened,
                      "actions_sha256":{k:x.hexdigest() for k,x in tr.actions.items()}},
                     allow_nan=False,sort_keys=True))

if __name__=="__main__":
    main()

