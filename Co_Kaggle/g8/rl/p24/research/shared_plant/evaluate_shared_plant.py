"""Evaluator-only shared-plant coordination replay with heat balance and rebound."""
import argparse
from collections import Counter
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

from Co_Kaggle.g8.rl.common.residual_rollout import rollout_residual
from Co_Kaggle.g8.rl.common.simulator import default_data_root
from Co_Kaggle.g8.rl.p10.checkpoint import load_policy as load_p10
from Co_Kaggle.g8.rl.p10.evaluate import manifest
from Co_Kaggle.g8.rl.p12.evaluate import simulator_seeds
from Co_Kaggle.g8.rl.p20.checkpoint import load_policy as load_p20
from Co_Kaggle.g8.rl.p23.checkpoint import load_policy as load_p23

from .inventory import inventory_kwh
from .replay_support import CASE, SEED, PLAN, STEPS, PHASES, TERMINAL, Evaluator, sha


def resolve_candidate_sources(snapshot):
    """Use a self-contained snapshot or the adjacent short_horizon implementation."""
    here=Path(__file__).resolve().parent
    actor_dir=snapshot.resolve() if snapshot else here
    names=("joint_plant_policy.py","joint_plant.py","heating_plan.py","room_allocate.py")
    fallback=here.parent/"short_horizon"/"candidate_snapshot"
    sources={name:actor_dir/name for name in names}
    if snapshot is None:
        for name in names[2:]:
            if not sources[name].is_file():
                sources[name]=fallback/name
    if not all(path.is_file() for path in sources.values()):
        raise ValueError(f"Missing candidate source file(s): {[n for n,p in sources.items() if not p.is_file()]}")
    sys.path.insert(0,str(fallback))
    sys.path.insert(0,str(actor_dir))
    return sources


class Traced:
    def __init__(self, actor, counter_attr, apply_key):
        self.actor, self.attr, self.key = actor,counter_attr,apply_key
        self.tick, self.day, self.intervened = 0,None,[]
        self.actions = {k:hashlib.sha256() for k in ("before","intervention","follow_through","all")}
    def counts(self):
        return getattr(self.actor,self.attr,{})
    def apply(self, baseline, obs, nominal):
        self.tick += 1
        self.day = baseline.comfort
        before = self.counts().get(self.key,0)
        action = self.actor.apply(baseline,obs,nominal)
        if self.counts().get(self.key,0) > before:
            self.intervened.append(self.tick)
            if not PLAN[0] <= self.tick <= PLAN[1]:
                raise ValueError(f"Planner applied outside preregistered interval at {self.tick}")
        phase = "before" if self.tick<PLAN[0] else "intervention" if self.tick<=PLAN[1] else "follow_through"
        for key in ("continuous_action","discrete_action"):
            blob=action[key].tobytes()
            self.actions["all"].update(blob)
            self.actions[phase].update(blob)
        return action

class SharedPlantMeter(Evaluator):
    def __init__(self,traced):
        super().__init__(traced)
        self.active=False
        self.sim=None
        self.reheat={}
        self.loop=None
        self.boundaries_plant={}
        self.data={name:Counter() for name in PHASES}
        self.minmax={name:[] for name in PHASES}
        self.zones={}
    def hook_solve(self,original):
        def read(sim,*args,**kwargs):
            self.sim=sim
            self.reheat.clear()
            self.loop=None
            self.active=True
            try:
                return original(sim,*args,**kwargs)
            finally:
                self.active=False
        return read
    def hook_reheat(self,original):
        def read(vav,supply,water):
            watt=float(original(vav,supply,water))
            if self.active:
                key=vav.device_id()
                if key in self.reheat:
                    raise ValueError(f"Duplicate VAV solve meter for {key}")
                if key not in self.zones:
                    self.zones[key]=tuple(self.sim.hvac.get_zones_for_vav(key))
                delivered=watt if vav.damper_setting>0 and vav.max_air_flow_rate>0 else 0.
                self.reheat[key]=(watt,delivered,float(vav.air_handler.supply_air_static_pressure_setpoint))
            return watt
        return read
    def hook_return(self,original):
        def read(sim,coil_w,air_temps):
            out=float(original(sim,coil_w,air_temps))
            if self.active:
                hws=sim.hvac.hot_water_system
                self.loop=(float(coil_w),float(hws.total_flow_rate),
                           float(hws._heat_source._current_temperature),out)
            return out
        return read
    def observe(self,info,response):
        from smart_buildings.smart_control.simulator import constants
        super().observe(info,response)
        if self.loop is None or not self.reheat:
            raise ValueError("Missing actual solve telemetry")
        t=self.traced.tick
        seconds=(info.end_timestamp.seconds-info.start_timestamp.seconds
                 +(info.end_timestamp.nanos-info.start_timestamp.nanos)/1e9)
        coil_w,flow,supply,returned=self.loop
        assert seconds>0 and math.isclose(coil_w,math.fsum(x[0] for x in self.reheat.values()),
                                          abs_tol=1e-5,rel_tol=1e-9)
        hws=self.sim.hvac.hot_water_system
        if not math.isclose(returned,hws.return_water_temperature_sensor,abs_tol=1e-10):
            raise ValueError("Return temperature differed after the solve")
        physical_water_w=constants.WATER_DENSITY*constants.WATER_HEAT_CAPACITY*flow*(supply-returned)
        heating=set(z for key,vals in self.reheat.items() if vals[2]>0
                    for z in self.zones[key])
        occupied_no_running_air=sum(z.average_occupancy>0 and k not in heating
                                    for k,z in info.zone_reward_infos.items())
        d={"vav_coil_net_reheat_kwh":coil_w*seconds/3.6e6,
           "vav_coil_positive_reheat_kwh":math.fsum(max(0.,x[0]) for x in self.reheat.values())*seconds/3.6e6,
           "room_applied_vav_coil_net_reheat_kwh":math.fsum(x[1] for x in self.reheat.values())*seconds/3.6e6,
           "water_side_exchange_kwh":physical_water_w*seconds/3.6e6,
           "absolute_water_balance_residual_kwh":abs(physical_water_w-coil_w)*seconds/3.6e6,
           "water_flow_volume_m3":flow*seconds,
           "loop_positive_flow_steps":int(flow>0.0),
           "return_k_times_m3":returned*flow*seconds,
           "supply_k_times_m3":supply*flow*seconds,
           "reward_occupied_without_running_ahu_zone_steps":occupied_no_running_air}
        for name,(first,last) in PHASES.items():
            if first<=t<=last:
                self.data[name].update(d)
                if flow>0.:
                    self.minmax[name].append(returned)
        if t==1 or t in TERMINAL:
            self.boundaries_plant[str(t)]={"thermal_inventory_above_294k":inventory_kwh(self.sim),
                                           "actual_cached_tank_temperature_k":float(hws._heat_source._current_temperature),
                                           "measured_return_water_temperature_k":returned,
                                           "loop_flow_m3_s":flow}
    def report_detail(self):
        res={}
        for name,cc in self.data.items():
            record=dict(cc)
            v=record["water_flow_volume_m3"]
            for key in ("return","supply"):
                weighted=record.pop(key+"_k_times_m3")
                record[key+"_water_flow_weighted_k"] = weighted/v if v>0 else None
            record["return_water_at_flow_min_k"]=min(self.minmax[name],default=None)
            record["return_water_at_flow_max_k"]=max(self.minmax[name],default=None)
            res[name]=record
        return res

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("p20","p23","shared"),required=True)
    parser.add_argument("--snapshot",type=Path)
    parser.add_argument("--actor",default="joint_plant_policy:JointPlantActor")
    parser.add_argument("--counter-attr",default="planner_counts")
    parser.add_argument("--apply-key",default="applied")
    args=parser.parse_args()
    root=default_data_root()
    item=next(c for c in manifest() if c["scenario"]==CASE and c["source"]=="shipped")
    cfg=root/"smart_buildings/training_scenarios"/CASE/"config.gin"
    source_digests={}
    if args.arm=="p20":
        actor=load_p20()
    elif args.arm=="p23":
        actor=load_p23()
    else:
        sources=resolve_candidate_sources(args.snapshot)
        source_digests={key:sha(p) for key,p in sources.items()}
        for key,p in sources.items():
            found=importlib.import_module(p.stem)
            if Path(found.__file__).resolve()!=p.resolve():
                raise ValueError(f"Imported the wrong candidate source module: {key}")
        module,name=args.actor.split(":",1)
        actor=getattr(importlib.import_module(module),name)(load_p10().parent,enabled=True,active_step_range=PLAN)
    tr=Traced(actor,args.counter_attr,args.apply_key)
    ev=SharedPlantMeter(tr)
    print("START",args.arm,CASE,STEPS,PLAN,flush=True)
    with simulator_seeds(root,SEED) as seeds:
        from smart_buildings.smart_control.simulator.simulator_flexible_floor_plan import SimulatorFlexibleGeometries as Sim
        from smart_buildings.smart_control.simulator.vav import Vav
        k="_calculate_return_water_temperature_from_reheat"
        with (patch.object(Sim,"execute_step_sim",ev.hook_solve(Sim.execute_step_sim)),
              patch.object(Vav,"compute_reheat_energy_rate",ev.hook_reheat(Vav.compute_reheat_energy_rate)),
              patch.object(Sim,k,ev.hook_return(getattr(Sim,k)))):
            row=rollout_residual((root,CASE,STEPS,item["seed"],tr),config_path=cfg,observe_reward=ev.observe)
    if row["terminated"] or row["truncated"]:
        raise ValueError("Unexpected episode status on prefix")
    if args.arm=="shared":
        if source_digests!={key:sha(p) for key,p in sources.items()}:
            raise ValueError("Snapshot code changed during evaluation")
        if actor.applied_steps!=tr.intervened or tr.counts().get(args.apply_key,0)!=len(tr.intervened):
            raise ValueError("Planner application count/ticks did not match exactly")
    print(json.dumps({**row,"arm":args.arm,"simulator_seeds":seeds,"scenario_seed":item["seed"],
                      "config_sha256":sha(cfg),"candidate_source_sha256":source_digests,
                      "plan_steps_inclusive":PLAN,"phase_ranges_inclusive":PHASES,"phases":ev.report(row),
                      "terminal_and_boundary":ev.boundaries,"plant_boundary":ev.boundaries_plant,
                      "actual_plant_phases":ev.report_detail(),
                      "counters":tr.counts(),"applied_steps":tr.intervened,
                      "actions_sha256":{k:x.hexdigest() for k,x in tr.actions.items()}},
                     allow_nan=False,sort_keys=True))

if __name__=="__main__":
    main()

