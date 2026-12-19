"""Experimental centralized all-AHU heat/pump schedules, development only."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np

from Co_Kaggle.g8.rl.p23.model import AdaptiveBuildingActor, AdaptiveMaterialZoneResponse
from heating_plan import HeatingPlanner, Stage, step_state
from room_allocate import Plant


class CapturingResponse(AdaptiveMaterialZoneResponse):
    """Expose the exact P23 decision-time free and current state to central planner."""
    def predict(self, *args, **kwargs):
        current, idle = super().predict(*args, **kwargs)
        self.decision_idle = idle.copy()
        return current, idle


@dataclass(frozen=True)
class Path:
    x: np.ndarray
    free: np.ndarray
    stages: tuple[Stage,...]
    gas: float
    electric: float
    debt: float = 0.0


class JointPlantActor(HeatingPlanner):
    HORIZON = 4
    LOCAL_LIMIT = 7
    DEPTHS = (0.0, 0.20, 0.45)
    # One-sided absolute cold-error guard on B7 baseline audit (interpolate
    # horizons 1 and 3; 4 is between 3 and 6). No ridge center correction.
    COLD_GUARD = (0.048, 0.091, 0.133, 0.218)
    MIN_GAS_SAVING = 0.02
    MIN_SCORE_PART_SAVING = 0.01
    PUMP_KW = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)

    def __init__(self, parent, *, enabled=True, active_step_range=None, **kwargs):
        self._day_bands = None
        super().__init__(parent, enabled=enabled, active_step_range=active_step_range, **kwargs)

    def _make_response(self, baseline, zones, temperature):
        return CapturingResponse(
            temperature, self.initial_gain(baseline, zones),
            adapt_memory=self.adapt_memory, tail_safe=self.tail_safe,
            adaptive_materials=self.adaptive_materials,
        )

    def targets(self, baseline, now, soon, people):
        lo, hi = super().targets(baseline, now, soon, people)
        self._day_bands = (lo.copy(), hi.copy())
        return lo, hi

    def dispatch(self, *args, **kwargs):
        # Do not run independent per-AHU planner; collect a complete P23 action
        # first and intervene only after seeing the shared hydronic demand.
        return AdaptiveBuildingActor.dispatch(self, *args, **kwargs)

    @staticmethod
    def _energy_metrics(gas, electric, pe, ce, pg, cg):
        return pe*electric + pg*gas, ce*electric+cg*gas

    @staticmethod
    def _changed(a, b):
        return (a.run != b.run or not np.allclose(a.airborne,b.airborne,atol=2e-6,rtol=0.0)
                or not np.allclose(a.valve,b.valve,atol=2e-6,rtol=0.0)
                or (a.run and abs(a.supply-b.supply)>2e-6))

    def _fuel_electr(self, plans):
        """One pump and one heat loop across all AHUs; no independent pumps."""
        gas = sum(p.gas + p.debt for p in plans)
        other = 0.0
        pump = 0.0
        for h in range(self.HORIZON):
            f = np.concatenate([p.stages[h].valve for p in plans])
            pump += self.PUMP_KW * float(f.max())**2 * float(f.sum())
            for p in plans:
                stage = p.stages[h]
                own_valve = stage.valve
                own_pump = self.PUMP_KW*float(own_valve.max())**2*float(own_valve.sum())
                other += max(0.0,stage.electr-own_pump)
        return gas, other+pump, pump

    def _local_bank(self, x, f, g, m, lo, hi, area, outdoor, original, plant):
        ref = Path(x,f,(),0.,0.)
        trajectory = []
        for h in range(self.HORIZON):
            a = original if h==0 else self._fallback_continuation(
                ref.x,ref.free,g,lo,hi,area,outdoor,plant)
            xx,ff=step_state(ref.x,ref.free,g,m,a)
            ref=Path(xx,ff,ref.stages+(a,),ref.gas+a.heat,ref.electric+a.electr)
            trajectory.append(ref)
        beam = [Path(x,f,(),0.,0.)]
        for h,r in enumerate(trajectory):
            # Have stricter bounds than nominal P23 on deliberate interventions,
            # while never asking the reference to certify itself as robust.
            floor = np.minimum(lo-0.01,r.x-0.008) + self.COLD_GUARD[h]
            ceiling = np.maximum(hi+0.01,r.x+0.008)
            if np.any(floor>ceiling):
                return [ref]
            opts=[]
            for p in beam:
                acts=[]
                if np.all((p.free>=floor)&(p.free<=ceiling)):
                    acts.append(self._off(x))
                for d in self.DEPTHS:
                    c=self._allocated_stage(p.x,p.free,g,floor,ceiling,area,outdoor,plant,d)
                    if c is not None:
                        acts.append(c)
                if h==0:
                    acts.append(original)
                for c in acts:
                    xx,ff=step_state(p.x,p.free,g,m,c)
                    if np.any((xx<floor-1e-8)|(xx>ceiling+1e-8)):
                        self.planner_counts["local_comfort_reject"]+=1
                        continue
                    deficit = np.maximum(r.x-xx, r.free-ff)
                    if h+1==self.HORIZON and (
                        np.any(deficit>0.035) or np.any(xx>r.x+0.55)
                    ):
                        self.planner_counts["local_terminal_reject"]+=1
                        continue
                    heat_debt = float(np.sum(np.maximum(0.0,deficit)/g))
                    opts.append(Path(xx,ff,p.stages+(c,),p.gas+c.heat,p.electric+c.electr,heat_debt))
            if not opts:
                self.planner_counts["no_local_path"]+=1
                return [ref]
            # Retain low fuel, plus low pump-peak alternatives even if locally
            # less attractive. Plant-level search, not local decisions, wins.
            n = self.LOCAL_LIMIT
            opts.sort(key=lambda p:p.gas+2.0*p.electric+0.65*p.debt)
            beam=opts[:(n+1)//2]
            # Hydraulic diversity: prefer less simultaneous valve peak without
            # spending unbounded extra heat in the pruned local set.
            pool=opts[(n+1)//2:]
            pool.sort(key=lambda p: p.gas+0.7*p.debt+5.0*sum(float(z.valve.max())**2 for z in p.stages))
            beam+=pool[:n-len(beam)]
        return [ref]+beam

    def _make_first(self, action, refs, plans, overrides, baseline):
        from joint_plant import allocate_shared_water

        heat=np.concatenate([np.maximum(0.0,p.stages[0].intercept-p.stages[0].airborne*p.stages[0].supply)
                             for p in plans])
        supply=np.concatenate([np.full_like(p.stages[0].airborne,p.stages[0].supply) for p in plans])
        air=np.concatenate([p.stages[0].airborne for p in plans])
        # Only the actual heating needed by the selected first plan, never the
        # old per-AHU pump ratios, enters the single shared selection.
        w=allocate_shared_water(heat, air, supply, self.ctx_tank)
        if w is None:
            self.planner_counts["global_hydraulic_reject"] += 1
            return None
        if not np.allclose(w.delivered_kw, heat, rtol=2e-5,atol=2e-6):
            raise ValueError("Shared encoding does not realize planned reheat")
        c=action["continuous_action"].copy()
        d=action["discrete_action"].copy()
        for u,p in zip(baseline.ahus,plans,strict=True):
            a=p.stages[0]
            d[u["run"]]=int(a.run)
            if not a.run:
                c[u["pressure"]]=-1.0
                for z in u["zones"]:
                    c[z["damper"]]=-1.0
                continue
            c[u["pressure"]]=float(np.clip(.2*a.peak**2-1,-1,1))
            c[u["supply"]]=float(np.clip((a.sat-295)/10,-1,1))
            c[u["recirc"]]=float(np.clip(2*a.recirc-1,-1,1))
            for z, dm in zip(u["zones"],a.damper,strict=True):
                c[z["damper"]]=float(np.clip(2*dm-1,-1,1))
        zindices=[z["valve"] for u in baseline.ahus for z in u["zones"]]
        c[zindices]=w.valve_commands
        c[baseline.water_pressure]=w.pressure_command
        d[baseline.water_run]=int(np.any(heat>1e-8))
        if c[baseline.water_supply] != action["continuous_action"][baseline.water_supply]:
            raise AssertionError("This arm cannot alter hot-water temperature commands")
        if np.array_equal(c,action["continuous_action"]) and np.array_equal(d,action["discrete_action"]):
            self.planner_counts["global_identical_action"] += 1
            return None
        self.response.pending=(air*supply+heat,air)
        self.previous_valves=(
            self._normalized_flow(c,zindices,baseline.water_pressure) if d[baseline.water_run] else None
        )
        self.prev_ahu_cmd_flow=[
            float(p.stages[0].airborne.sum())/self.AIR_RHO_CP for p in plans
        ]
        return {"continuous_action":c,"discrete_action":d}

    def apply(self, baseline, obs, nominal):
        emergency0=self.decisions.get("emergency_tail_safe",0)
        heated0=self.heated_steps_ago
        out=super().apply(baseline,obs,nominal)
        if not self.planning_enabled or self.response is None or self._day_bands is None:
            return out
        t=self.response.steps
        if self.active_step_range is not None and not self.active_step_range[0]<=t<=self.active_step_range[1]:
            return out
        self.planner_counts["window_calls"] += 1
        if (len(baseline.ahus)!=4 or self.hvac_id is None or self.hvac_id.is_ashp
                or self.decisions.get("emergency_tail_safe",0)>emergency0
                or not(self.ctx_now and self.ctx_soon) or self.ctx_empty or self.ctx_eod_off
                or self.day_steps<6 or self.end_steps>0
                or not (349.5<=self.ctx_tank<=350.)
                or not np.isfinite(self.ctx_people) or self.ctx_people<1):
            self.planner_counts["safe_gate_reject"] += 1
            return out
        current=self.response.prev_current
        free=self.response.decision_idle
        gains, mem=self.response.gain, self.response.memory
        a0, i0=self.response.pending[1], self.response.pending[0]
        if self.previous_valves is None or not np.any(a0>0):
            self.planner_counts["no_heat_gate_reject"] += 1
            return out
        fl=self.previous_valves
        lower,upper=self._day_bands
        lo,hi=baseline.comfort
        c=out["continuous_action"]
        d=out["discrete_action"]
        plants=[]; initials=[]; units_with_heat=0
        for j,u in enumerate(baseline.ahus):
            s=self.slices[id(u)]
            air=a0[s]
            outside=self.ctx_outdoor[j]
            if not (248.0<=outside<=lo-3.0) or np.any(current[s] < lower[s]-.40):
                self.planner_counts["temperature_gate_reject"]+=1
                return out
            p=Plant(air_per_peak=self.AIR,water_per_valve=self.WATER,min_peak=self.hvac_id.min_peak,
                    max_peak=1.60,min_damper=self.hvac_id.min_damper,
                    max_airflow=self.hvac_id.get_ahu_max_flow(j)*self.AIR_RHO_CP,
                    max_recirc=min(.7,self.hvac_id.max_recirc),discharge_k=self.DISCHARGE)
            plants.append(p)
            a=self.areas[id(u)]
            if not d[u["run"]]:
                initials.append(self._off(air,kind="reference"))
                continue
            rec=(1.0+float(c[u["recirc"]]))/2.0
            sat=295+10*float(c[u["supply"]])
            peak=math.sqrt(max(0,(float(c[u["pressure"]])+1)/.2))
            mix=rec*float(a@current[s])+(1.-rec)*outside
            if mix>sat+1e-4 or peak>p.max_peak+1e-5:
                self.planner_counts["mixed_or_pressure_reject"]+=1
                return out
            dm=(1.0+c[[z["damper"] for z in u["zones"]]])/2.
            initial=self._stage_from_arrays(sat,rec,peak,air,fl[s],min(sat,mix),
                                            kind="reference",damper=dm)
            initials.append(initial)
            units_with_heat+=int(initial.heat>1e-6)
        if units_with_heat<2:
            self.planner_counts["single_unit_gate_reject"]+=1
            return out

        self.planner_counts["screened"]+=1
        banks=[]
        for j,u in enumerate(baseline.ahus):
            s=self.slices[id(u)]
            banks.append(self._local_bank(current[s],free[s],gains[s],mem[s],lower[s],upper[s],
                                          self.areas[id(u)],self.ctx_outdoor[j],initials[j],plants[j]))
        self.planner_counts["units_with_options"]+=sum(len(b)>1 for b in banks)
        reference=tuple(b[0] for b in banks)
        ref_g,ref_e,ref_pump=self._fuel_electr(reference)
        step_hour=int(self.ctx_hod)%24 if math.isfinite(self.ctx_hod) else 12
        pe=(self.WEEKDAY_PRICE if self.ctx_weekday else self.WEEKEND_PRICE)[step_hour]/100.
        ce=self.GRID_CARBON[step_hour]/1000.
        ref_cost,ref_co2=self._energy_metrics(ref_g,ref_e,pe,ce,self.PRICE_GAS,self.CARBON_GAS)
        if not(ref_g>1e-6 and ref_cost>1e-6 and ref_co2>1e-6):
            return out
        winner=None
        for combo in product(*banks):
            changed_count=sum(self._changed(p.stages[0],r.stages[0])
                              for p,r in zip(combo,reference,strict=True))
            if not changed_count:
                continue
            self.planner_counts["joint_combinations_checked"]+=1
            gas,electr,pump=self._fuel_electr(combo)
            if gas>ref_g*(1.0-self.MIN_GAS_SAVING):
                self.planner_counts["joint_gas_gate_reject"]+=1
                continue
            cost,co2=self._energy_metrics(gas,electr,pe,ce,self.PRICE_GAS,self.CARBON_GAS)
            if cost>ref_cost*(1.0-self.MIN_SCORE_PART_SAVING) or co2>ref_co2*(1.0-self.MIN_SCORE_PART_SAVING):
                self.planner_counts["joint_dual_gate_reject"]+=1
                continue
            score=(0.5*cost/ref_cost + 0.5*co2/ref_co2)
            if winner is None or score<winner[0]:
                winner=(score,combo,changed_count,gas,electr,pump,cost,co2)
        if winner is None:
            self.planner_counts["no_joint_improvement"]+=1
            return out
        _,p,changed_count,gas,electr,pump,cost,co2=winner
        candidate=self._make_first(out,reference,p,changed_count,baseline)
        if candidate is None:
            return out
        if not candidate["discrete_action"][baseline.water_run]:
            self.heated_steps_ago=heated0+1
        self.planner_counts["applied"]+=1
        self.planner_counts["first_changed_ahu_sum"]+=changed_count
        self.planner_counts["all_four_joint_decisions"]+=1
        self.planner_counts["modeled_gas_fraction_sum"]+=1.0-gas/ref_g
        self.planner_counts["modeled_carbon_fraction_sum"]+=1.0-co2/ref_co2
        self.planner_counts["shared_pump_fraction_sum"]+=1.0-pump/ref_pump if ref_pump else 0.0
        self.applied_steps.append(t)
        return candidate
