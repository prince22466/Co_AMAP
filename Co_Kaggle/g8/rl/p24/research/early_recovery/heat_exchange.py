"""Development-only passive audit of flow/heat exchange around cold recovery.

Reads P23 physical telemetry from trace_mixed.py. No simulator rollout, no
occupancy labels or held-out buildings. Returns fixed-trace counterfactual
accounting, not a simulator score or proof of policy performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from Co_Kaggle.g8.rl.common.simulator import default_data_root, simulator_working_directory

AIR = 1.2 * 1006.0
CW = 4.18e6
W_TO_KWH = 1./12000.
EARLY_START, EARLY_STOP, DEADLINE = 272, 276, 288
FLOOR = 294.0
PUMP_BAR_MAX = 20.0


def _stats(ds):
    return [float(ds.min()), float(ds.max())]


def _ratio(m, pressures):
    return m["design_flow"] * np.sqrt(pressures/m["design_pa"])


def _water_cap(tank, supply, m):
    return CW*m["kv"]*np.sqrt(PUMP_BAR_MAX)/3600.*np.maximum(0, tank-supply)


def _coil_cap(flow, supply, tank, m):
    return np.minimum(_water_cap(tank,supply,m),
        AIR*flow*np.maximum(0,np.minimum(tank,m["discharge"])-supply))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_slopes(config, start_timestamp, steps):
    """The two independent cost/carbon marginal score changes for one kWh."""
    from smart_buildings.smart_control.reward.electricity_energy_cost import ElectricityEnergyCost
    from smart_buildings.smart_control.reward.natural_gas_energy_cost import NaturalGasEnergyCost

    gin = config.read_text()
    params = {name: float(re.search(fr"^{name}\s*=\s*([0-9.]+)",gin,re.M)[1])
              for name in ("time_step_sec","max_natural_gas_rate","max_electricity_rate",
                           "energy_cost_weight","carbon_emission_weight")}
    gas,elec = NaturalGasEnergyCost(), ElectricityEnergyCost()
    dt=pd.Timedelta(seconds=params["time_step_sec"])
    slopes=[]
    for t in range(EARLY_START, DEADLINE+12):
        # The reward uses the timestamp that has already advanced
        # past the solve, then the following dt.
        begin,end=start_timestamp+(t+1)*dt,start_timestamp+(t+2)*dt
        components=[]
        for field in ("cost","carbon"):
            E,G=getattr(elec,field),getattr(gas,field)
            denom=E(begin,end,params["max_electricity_rate"])+G(begin,end,params["max_natural_gas_rate"])
            w=params["energy_cost_weight" if field=="cost" else "carbon_emission_weight"]
            kw=3.6e6/params["time_step_sec"]
            components.append(np.array([G(begin,end,kw),E(begin,end,kw)])*w/denom/steps)
        slopes.append(components)
    return np.pad(np.asarray(slopes),((EARLY_START,0),(0,0),(0,0)),constant_values=0.)


class BuildingAudit:
    def __init__(self, trace, env, config):
        self.z, self.env = trace, env
        m = self.m = json.loads(str(trace["metadata"]))
        self.site = m["row"]["scenario"]
        assert self.site in ("building_train_2/fairbanks_2", "building_train_7/fairbanks_7")
        assert m["config_sha256"] == _digest(config)
        assert m["header_resistance"] == 0.
        for key in ("design_flow", "design_pa", "kv", "discharge", "damper_floor",
                    "ahu_floor", "ahu_recirc_cap", "ahu_max_flow", "ahu_fan_eff"):
            m[key] = np.asarray(m[key], dtype=float)
        self.group = np.array([m["ahu_ids"].index(a) for a in m["room_ahu"]])
        self.sim = env.building.simulator
        if self.sim.time_step_sec != 300.:
            raise ValueError("This audit expects a five minute timestep")
        names = m["vav_ids"]
        assert list(self.sim._coupled_vavs) == names
        start = self.sim.start_timestamp
        lo, hi = self.sim.hvac.schedule.get_temperature_window(start + pd.Timedelta(minutes=5*DEADLINE))
        assert lo == FLOOR
        self.high = hi
        self.slopes = score_slopes(config, start, m["step"])
        self.s = s = self.sim._solver
        conv = self.sim.weather_controller.get_air_convection_coefficient(start)
        assert all(self.sim.weather_controller.get_air_convection_coefficient(
            start+pd.Timedelta(minutes=5*t)) == conv for t in range(m["step"]))
        self.factor = splu(s.matrix(conv), permc_spec="MMD_AT_PLUS_A")
        self.response = np.hstack([self.factor.solve(s._applied[:,a:a+8].toarray())
            for a in range(0,len(names),8)])
        self.S = s._sensed @ self.response
        self.temp, self.post = np.asarray(trace["pre"]), np.asarray(trace["post"])
        self.F, self.Q, self.Ts, self.Tw = trace["plant"].transpose(2,0,1)
        self.recirc = trace["ahus"][:,:,0]
        self.pressure = trace["ahus"][:,:,1]
        self.capacitance = s._capacitance_rate
        self.mass_capacity = np.divide(s._mass_coupling, s._mass_gained,
                                     out=np.zeros_like(s._mass_coupling), where=s._mass_gained > 0)
        self.targets = np.argsort(self.post[DEADLINE-1])[:2]
        self.names = np.array(names)
        self.ahus = np.array(m["ahu_ids"])

    def step_delta(self, t, dx, dm, new_flow, dq):
        # Linearized differences between this and the recorded P23 step.
        # SAT frozen even in recirculation; no stochastic cell reshuffling
        # of the unobserved temperature perturbation during passive replay.
        g = AIR*new_flow
        forcing = dq + (g-AIR*self.F[t])*(self.Ts[t]-self.post[t])
        base = self.factor.solve(self.capacitance*dx + self.s._mass_coupling*dm)
        correction = np.linalg.solve(np.eye(len(g)) + g[:,None]*self.S,
                                     forcing - g*(self.s._sensed @ base))
        next_x = base + self.response@correction
        next_m = self.s._mass_retained*dm + self.s._mass_gained*next_x
        delta_room = self.s._sensed@next_x
        np.testing.assert_allclose(delta_room, self.s._sensed @ base + self.S@correction,
                                   rtol=0.,atol=2e-8)
        return next_x, next_m, delta_room

    def _pumps(self, t, dq):
        # Minimum same-head water-movement change under physical unsaturated
        # conversion. Real pump may already move more than coil saturation needs.
        min_d_water = np.divide(dq, CW*(self.Tw[t]-self.Ts[t]),
                                out=np.zeros_like(dq), where=self.Tw[t]>self.Ts[t]+1e-8)
        return min_d_water.sum() * (PUMP_BAR_MAX*1e5/self.m["pump_eff"])

    def early_dampers(self, damper, begin=EARLY_START, end=EARLY_STOP):
        dx = np.zeros_like(self.capacitance)
        dm = dx.copy()
        qsum, fsum, psum, outdoors, stored = 0.,0.,0.,0.,0.
        pending = []
        weighted_debits = np.zeros(2,dtype=float)
        for t in range(begin, DEADLINE+12):
            new_flow, dq = self.F[t].copy(), np.zeros_like(self.Q[t])
            if t < end:
                pp = self.pressure[t,self.group]
                max_flow = _ratio(self.m, pp)
                new_flow[self.targets] = np.maximum(new_flow[self.targets], damper*max_flow[self.targets])
                weighted_new = np.bincount(self.group,weights=new_flow,minlength=len(self.ahus))
                assert np.all(weighted_new < self.m["ahu_max_flow"]+1e-7)
                cap = _coil_cap(new_flow, self.Ts[t], self.Tw[t], self.m)
                active_targets=self.targets[pp[self.targets]>0.]
                dq[active_targets] = np.maximum(0,cap[active_targets]-self.Q[t,active_targets])
                df = new_flow - self.F[t]
                r = self.recirc[t,self.group]
                fan = float(np.sum(df*pp*(2.-r)/self.m["ahu_fan_eff"][self.group]))*W_TO_KWH
                coil = float(dq.sum())*W_TO_KWH
                pump = float(self._pumps(t,dq))*W_TO_KWH
                fsum += fan
                qsum += coil
                psum += pump
                weighted_debits += self.slopes[t] @ [coil, fan+pump]
                outdoors += float(np.sum(AIR*df*(1.-r)*(self.post[t]-self.z["outside"][t])))*W_TO_KWH
            dx,dm,d = self.step_delta(t,dx,dm,new_flow,dq)
            stored = float(self.capacitance@dx+self.mass_capacity@dm)*W_TO_KWH
            if (t+1) in (end, DEADLINE, DEADLINE+12):
                pending.append(dict(solve_step=t+1, screen_target_delta_k=d[self.targets].tolist(),
                    screen_target_temp_k=(self.post[t]+d)[self.targets].tolist(),
                    baseline_target_temp_k=self.post[t,self.targets].tolist(),
                    total_building_air_wall_slab_delta_kwh=stored,
                    min_room_delta_k=float(d.min())))
        # If compensating only with gas, even placing the entire repayment
        # at the best step for each metric cannot evade this lower bound.
        gas_credit_slopes=self.slopes[end:DEADLINE+12,:,0]
        gas_repay_min=weighted_debits/gas_credit_slopes.max(axis=0)
        return dict(target_damper=damper,first_solve_step=begin+1,last_solve_step=end,
                    extra_coil_kwh=qsum,extra_fan_kwh=fsum,
                    fixed_tank_matched_gas_equals_coil_sensitivity={
                        "added_weighted_cost":float(weighted_debits[0]),
                        "added_weighted_carbon":float(weighted_debits[1]),
                        "gas_only_repay_kwh_lower_bound_for_weighted_cost":float(gas_repay_min[0]),
                        "gas_only_repay_kwh_lower_bound_for_weighted_carbon":float(gas_repay_min[1]),
                        "extra_electricity_kwh_to_repay_if_raw_electric_also_no_higher":fsum+psum,
                    },
                    same_head_estimated_incremental_pump_kwh=psum,
                    extra_fresh_air_mix_burden_kwh=outdoors,
                    frozen_step_snapshots=pending)

    def transfer(self, t, lagged, selected):
        flow, q, s, w = self.F[t], self.Q[t], self.Ts[t], self.Tw[t]
        observed = self.temp[t-1] if lagged else self.post[t]
        cold = self.targets if selected else np.argsort(observed)[:2]
        fmax = _ratio(self.m, self.pressure[t,self.group])
        fmin = self.m["damper_floor"]*fmax
        changed_flow, changed_q = flow.copy(), q.copy()
        transfers = []
        for dest in cold:
            if observed[dest] >= FLOOR-.3:
                continue
            donors = np.flatnonzero((self.group==self.group[dest]) &
                (observed >= FLOOR + (.1 if lagged else 0.)) &
                (changed_flow > fmin + 1e-8))
            for src in donors[np.argsort(-observed[donors])]:
                if s[src] >= observed[src]-1e-6 or changed_q[src] < 1e-7:
                    continue
                # Preserve the donor room's net heat rate at the causal lagged
                # temperature, or at the true solve-end temperature for oracle.
                cut_per_flow = AIR*(observed[src]-s[src])
                delta = min(changed_flow[src]-fmin[src], fmax[dest]-changed_flow[dest],
                            changed_q[src]/cut_per_flow)
                if delta <= 1e-6:
                    continue
                cut = delta*cut_per_flow
                spend = np.minimum(.95*cut, .98*cut*max(0.,w[dest]-s[dest])/max(1e-8,w[src]-s[src]))
                new_cap = _coil_cap(changed_flow[dest]+delta,s[dest],w[dest],
                    {k:self.m[k][dest] for k in ("kv","discharge")})
                spend = min(spend, new_cap-changed_q[dest])
                if spend <= AIR*delta*(observed[dest]-s[dest]) + 1e-8:
                    continue
                if _coil_cap(changed_flow[src]-delta,s[src],w[src],
                        {k:self.m[k][src] for k in ("kv","discharge")}) + 1e-4 < changed_q[src]-cut:
                    continue
                changed_flow[[src,dest]] += (-delta,delta)
                changed_q[[src,dest]] += (-cut,spend)
                transfers.append((src,dest,cut,spend))
        return changed_flow, changed_q-q, transfers

    def screen_transfers(self, lagged, selected, before, after):
        # Independent feasible-at-origin moves only: with actual performance
        # trace data (no live controller), use physical solve to reject each
        # candidate that makes an already out-of-band room worse or pushes
        # an in-band room out. No frozen-state sums claimed as rollout.
        totals = dict(accepted_ticks=0,proposed_ticks=0,number_room_pairs=0,
                      coil_kwh_avoided=0.,pump_kwh_avoided=0.,extra_cold_room_net_kwh=0.,
                      cold_rooms_warmed_max_K=0., min_comfort_margin_k=0.)
        V = np.zeros_like(self.capacitance)
        room_entries = []
        for t in range(before,after):
            new_flow,dq,transfers = self.transfer(t,lagged,selected)
            if not transfers:
                continue
            totals["proposed_ticks"]+=1
            gdelta = AIR*(new_flow-self.F[t])
            np.testing.assert_allclose(np.bincount(self.group,weights=gdelta),
                                       0.,rtol=0.,atol=1e-8)
            _,_,delta = self.step_delta(t,V,V,new_flow,dq)
            new=self.post[t]+delta
            lower=np.minimum(self.post[t],FLOOR)
            upper=np.maximum(self.post[t],self.high)
            if np.any(new<lower-1e-6) or np.any(new>upper+1e-6):
                continue
            add = [(src,dest) for src,dest,_,_ in transfers]
            ds=np.unique([dest for _,dest in add])
            totals["accepted_ticks"]+=1
            totals["number_room_pairs"] += len(transfers)
            totals["coil_kwh_avoided"] -= float(dq.sum())*W_TO_KWH
            totals["pump_kwh_avoided"] -= float(self._pumps(t,dq))*W_TO_KWH
            g= AIR*new_flow
            rate = dq+gdelta*(self.Ts[t]-self.post[t])-g*delta
            totals["extra_cold_room_net_kwh"] += float(rate[ds].sum())*W_TO_KWH
            totals["cold_rooms_warmed_max_K"]=max(totals["cold_rooms_warmed_max_K"],float(delta[ds].max()))
            totals["min_comfort_margin_k"]=min(totals["min_comfort_margin_k"],float(min((new-lower).min(),(upper-new).min())))
            room_entries.extend((t+1,self.names[src],self.names[dest],float(cut)*W_TO_KWH,
                                 float(spend)*W_TO_KWH) for src,dest,cut,spend in transfers)
        return {**totals,"accepted_pairs_step_donor_recipient_cut_spend_kwh":room_entries}

    def run(self):
        outcome=dict(
            site=self.site, baseline=self.m["row"], forecast_targets_recorded_at_deadline=self.names[self.targets].tolist(),
            forecast_target_ahus=self.ahus[self.group[self.targets]].tolist(),
            seeds=self.m["seeds"], climate_steps_1_based=dict(lead=[273,276],normal_preheat_through_occupancy=[277,288]),
            target_flow_m3_s_lead_min_max=[_stats(self.F[EARLY_START:EARLY_STOP,i]) for i in self.targets],
            target_extra_coil_at_current_airflow_upper_kwh=sum(float(np.dot(
               (_coil_cap(self.F[t],self.Ts[t],self.Tw[t],self.m)-self.Q[t])[self.targets],
               self.pressure[t,self.group[self.targets]]>0.))
               for t in range(EARLY_START,EARLY_STOP))*W_TO_KWH,
            gross_reheat_pool_on_rooms_already_above_from_lagged_sensor_at_preheat_kwh={
              str(k):float(self.Q[EARLY_STOP:DEADLINE][self.temp[EARLY_STOP-1:DEADLINE-1] >= k].sum())*W_TO_KWH
              for k in (293.5,294.,294.1,294.25)},
            fixed_pressure_early_target_damper_arms=[self.early_dampers(d) for d in (.1,.25,.5,1.)],
            fixed_pressure_extend_or_replace_recovery_arms={
                "first_three_standard_recovery_solves":self.early_dampers(1.,EARLY_STOP,EARLY_STOP+3),
                "continuous_early_through_first_three_standard_solves":self.early_dampers(1.,EARLY_START,EARLY_STOP+3),
                "last_six_standard_recovery_solves":self.early_dampers(1.,DEADLINE-6,DEADLINE),
            })
        for lagged in (True,False):
            for region,lo,hi in (("normal_preheat",EARLY_STOP,DEADLINE),
                                 ("first_occupied_hour",DEADLINE,DEADLINE+12)):
                key=("lagged_selection" if lagged else "solve_end_oracle_selection") + "_" + region
                outcome[key]=self.screen_transfers(lagged,not lagged,lo,hi)
        return outcome


def case(path):
    trace=np.load(path,allow_pickle=False)
    m=json.loads(str(trace["metadata"]))
    root=default_data_root()
    if str(root) not in sys.path:
        sys.path.insert(0,str(root))
    from smart_buildings.evaluate import load_hybrid_environment
    cfg=root/"smart_buildings/training_scenarios"/m["row"]["scenario"]/"config.gin"
    with simulator_working_directory(root):
        env=load_hybrid_environment(cfg)
        env.metrics_path=None
        try:
            return dict(trace_sha256=_digest(path), config_sha256=_digest(cfg),
                        **BuildingAudit(trace,env,cfg).run())
        finally:
            env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces",type=Path,nargs="+",required=True)
    opt=p.parse_args()
    print(json.dumps(dict(scope=("Fixed-trace, development-only counterfactual. Exact linearized solver with "
        "frozen supply temperature, held unrelated commands, no stochastic cell permutation on perturbations, "
        "recorded water temperature and a generous 20 bar cap. First two forensic lead targets chosen from "
        "the solve-end deadline baseline, not a deployable forecast. Thermal stock and replayed meters are "
        "not equivalent; flow changes can alter closed-loop recoveries. Exchange candidates freeze "
        "fan pressure and total AHU airflow; 5% of donor coil watts reserved as potential gas saving, "
        "and a water-flow projection limits implied pump increase at fixed head. No occupancy is "
        "used. Exchange temperatures and physiological consequences still require closed-loop evaluation."),
        cases=[case(path) for path in opt.traces]),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
