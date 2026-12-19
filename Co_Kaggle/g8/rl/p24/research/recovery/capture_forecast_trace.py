"""Capture a passive, fresh P23 Fairbanks development trajectory for model fitting or checking."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch
import numpy as np
from Co_Kaggle.g8.rl.common.residual_rollout import rollout_residual
from Co_Kaggle.g8.rl.common.simulator import default_data_root
from Co_Kaggle.g8.rl.p10.evaluate import manifest
from Co_Kaggle.g8.rl.p12.evaluate import simulator_seeds
from Co_Kaggle.g8.rl.p23.checkpoint import load_policy

def collect(case, output, steps, seed):
    root=default_data_root()
    if str(root) not in sys.path:
        sys.path.insert(0,str(root))
    from smart_buildings.smart_control.simulator.simulator_flexible_floor_plan import SimulatorFlexibleGeometries
    from smart_buildings.smart_control.simulator.vav import Vav
    row=next(r for r in manifest() if r["scenario"]==case and r["source"]=="shipped")
    cfg=root/"smart_buildings/training_scenarios"/case/"config.gin"
    solve,reheat=SimulatorFlexibleGeometries.execute_step_sim,Vav.compute_reheat_energy_rate
    trace=defaultdict(list)
    st={"active":False,"step":0}

    def hook_solve(self,*a,**kw):
        st["meters"]={}
        pre=self.building.get_zone_average_temps()
        hvac=self.hvac
        if st["step"]==0:
            ahus=hvac.air_handler.ahus
            # Explicitly build join: full VAV ID, exactly one physical room.
            sensors=list(hvac.vavs)
            roomlists=[list(hvac.get_zones_for_vav(v)) for v in sensors]
            if any(len(rooms)!=1 for rooms in roomlists):
                raise ValueError(f"Nonunique VAV room {roomlists}")
            st.update(ahu_ids=[u.device_id() for u in ahus],vav_ids=sensors,
                room_ids=[k[0] for k in roomlists],
                room_ahu=[st_id for v in sensors for st_id in [hvac.vavs[v].air_handler.device_id()]],
                room_area=[len(self.building.room_dict[k[0]]) for k in roomlists],
                kv=[hvac.vavs[v]._reheat_max_water_flow_factor for v in sensors],
                design_pa=[hvac.vavs[v]._max_air_flow_static_pressure for v in sensors],
                design_flow=[hvac.vavs[v]._max_air_flow_rate for v in sensors],
                discharge=[hvac.vavs[v]._max_discharge_air_temperature for v in sensors],
                damper_floor=[hvac.vavs[v].min_damper_setting for v in sensors],
                header_resistance=hvac.hot_water_system._header_resistance,
                pump_eff=hvac.hot_water_system._pump._water_pump_efficiency,
                ahu_floor=[u._min_supply_air_static_pressure for u in ahus],
                ahu_recirc_cap=[u._max_recirculation for u in ahus],
                ahu_max_flow=[u._max_air_flow_rate for u in ahus],
                ahu_fan_eff=[u.fan_efficiency for u in ahus],ahu_cop=[u._cooling_cop for u in ahus])
        st["active"]=True
        outside=float(self._weather_controller.get_current_temp(self.current_timestamp))
        try:
            result=solve(self,*a,**kw)
        finally:
            st["active"]=False
        post=self.building.get_zone_average_temps()
        st["step"]+=1
        ahus=hvac.air_handler.ahus
        trace["outside"].append(outside)
        trace["pre"].append([pre[z] for z in st["room_ids"]])
        trace["post"].append([post[z] for z in st["room_ids"]])
        trace["plant"].append([st["meters"][v] for v in st["vav_ids"]])
        trace["ahus"].append([[u.recirculation,u.supply_air_static_pressure_sensor,
                                u.supply_air_temperature_setpoint,u.air_flow_rate] for u in ahus])
        return result

    def hook_reheat(self,supply,water):
        out=reheat(self,supply,water)
        if st["active"]:
            key=self.device_id()
            if key in st["meters"]:
                raise ValueError("Repeated coil tap")
            st["meters"][key]=(float(self.flow_rate_demand),float(out),float(supply),float(water))
        return out

    def observe(info,response):
        trace["rewards"].append([
           sum(x.natural_gas_heating_energy_rate for x in info.boiler_reward_infos.values()),
           sum(x.pump_electrical_energy_rate for x in info.boiler_reward_infos.values()),
           sum(x.blower_electrical_energy_rate for x in info.air_handler_reward_infos.values()),
           sum(abs(x.air_conditioning_electrical_energy_rate) for x in info.air_handler_reward_infos.values()),
        ])
        trace["occupancy"].append([float(info.zone_reward_infos[z].average_occupancy) for z in st["room_ids"]])

    print("START",case,steps,seed,flush=True)
    with (simulator_seeds(root,seed) as seeds,
          patch.object(SimulatorFlexibleGeometries,"execute_step_sim",hook_solve),
          patch.object(Vav,"compute_reheat_energy_rate",hook_reheat)):
        row=rollout_residual((root,case,steps,row["seed"],load_policy()),config_path=cfg,observe_reward=observe)
    if {len(v) for v in trace.values()}!={steps}:
        raise AssertionError("Waypoint traces have different lengths")
    payload={k:v for k,v in st.items() if k not in {"meters","active"}}
    payload.update(row=row,seeds=seeds,config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest())
    with output.open("xb") as f:
        np.savez_compressed(f,metadata=json.dumps(payload,allow_nan=False),**{k:np.asarray(v) for k,v in trace.items()})
    print(json.dumps({**row,"simulator_seeds":seeds,"trace_sha256":hashlib.sha256(output.read_bytes()).hexdigest()},
                     sort_keys=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=tuple(f"building_train_{i}/fairbanks_{i}" for i in (1, 2, 4, 7)), required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=432)
    p.add_argument("--seed",type=int,default=184271)
    a=p.parse_args()
    collect(a.case,a.out,a.steps,a.seed)
