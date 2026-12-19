"""Development-only paid next-step recovery variant of warm demand trim."""
from collections import Counter
import math

import numpy as np

from Co_Kaggle.g8.rl.p23.model import AdaptiveBuildingActor, AdaptiveMaterialZoneResponse
from joint_plant import assemble_global_water


class CapturingResponse(AdaptiveMaterialZoneResponse):
    def predict(self,*args,**kwargs):
        current,free=super().predict(*args,**kwargs)
        self.decision_free=free.copy()
        return current,free


class HeatDemandRepay(AdaptiveBuildingActor):
    """Modify warm rooms only; hold other rooms' airflow and valve demand exact.

    A removed heat command must leave the room above the native occupied floor
    at the first forecast and permits only physically bounded, paid next-step heat;
    no automatic permission is granted from empty-room inference. Every cut
    waits for its delayed sensor observation and temporarily locks out after
    a colder-than-forecast result. Real comfort is the experiment outcome.
    """
    GUARD_1 = 0.048
    GUARD_2 = 0.091
    CURRENT_SLACK = 0.08
    MAX_FIRST_COOL = 0.22
    MIN_CUT_KW = 0.08
    MIN_NET_CUT_KW = 0.08
    MAX_REPAY_FRACTION = 0.65
    MAX_COIL_CUT_FRACTION = 0.55
    MAX_FLOW_CUT_FRACTION = 0.35
    ARRIVAL_ROLLBACK_STEPS = 6

    def __init__(self,parent,*,enabled=True,active_step_range=None,**kwargs):
        self.enable_trim=enabled
        self.active_step_range=active_step_range
        self.planner_counts=Counter()
        self.applied_steps=[]
        super().__init__(parent,**kwargs)

    def reset(self):
        super().reset()
        self.trim_feedback={}
        self.next_trim_tick=None

    def _make_response(self,baseline,zones,temperature):
        return CapturingResponse(
            temperature,self.initial_gain(baseline,zones),
            adapt_memory=self.adapt_memory,tail_safe=self.tail_safe,
            adaptive_materials=self.adaptive_materials,
        )

    def _process_feedback(self,tick,lo):
        if self.next_trim_tick is None:
            self.next_trim_tick=np.zeros_like(self.response.last,dtype=int)
        for z,(feedback_tick,prediction) in list(self.trim_feedback.items()):
            if feedback_tick>tick:
                continue
            delta=float(self.response.last[z]-prediction)
            self.planner_counts["feedback_checks"]+=1
            if (not math.isfinite(delta) or delta < -self.GUARD_1
                    or self.response.last[z]<lo+0.01):
                self.next_trim_tick[z]=tick+self.ARRIVAL_ROLLBACK_STEPS
                self.planner_counts["feedback_lockouts"]+=1
            del self.trim_feedback[z]

    def _unit(self,u,cmd,air0,flow0,free,g,m,temperature,seen,sigma,outside,
              area,peak_limit,lo,hi,locked,tank):
        """One unit's causal trim; all non-target air and valves stay fixed."""
        rec=float(np.clip((float(cmd[u["recirc"]])+1.0)*.5,0.0,0.7))
        sat=295.0+10.0*float(cmd[u["supply"]])
        mixed=rec*float(area@temperature)+(1.0-rec)*outside
        supply=min(mixed,sat)
        if not (supply<lo-1.0):
            return None
        peak0=max(self.hvac_id.min_peak,
                  math.sqrt(max(0.,(float(cmd[u["pressure"]])+1.0)/.2)))
        q0=np.minimum(flow0*self.WATER*max(0.,tank-supply),
                      air0*max(0.,self.DISCHARGE-supply))
        x0=(free+g*(air0*supply+q0))/(1.0+g*air0)
        if np.any(~np.isfinite(x0)):
            return None
        active=(
            ~locked
            & (temperature>=lo+self.CURRENT_SLACK)
            & (seen>=lo+self.CURRENT_SLACK)
            & (temperature<=hi-0.18)
            & (seen<=hi-0.18)
            & (x0>=lo+self.GUARD_1)
            & (x0<=hi-0.10)
            & (q0>=self.MIN_CUT_KW*2.)
        )
        self.planner_counts["candidate_room_steps"]+=int(active.sum())
        if not np.any(active):
            return None

        # Do not plan against room telemetry better than this site's B7
        # active, one-sided 1/2-step P23 observer residual calibration. The
        # sigma increment makes hotter/noisier rooms more conservative.
        noise=np.clip(0.20*(sigma-0.025),0.0,0.07)
        min_x1=lo+self.GUARD_1+noise
        min_x2=lo+self.GUARD_2+noise
        # Permit a bounded next-step increase only if it can be paid in
        # full from the immediate reduction and the installed coil can
        # physically deliver it. Subtract the baseline's own repayment;
        # that heat requirement would exist even without our intervention.
        heat0=air0*supply+q0
        floor=np.maximum(min_x1,temperature-self.MAX_FIRST_COOL)
        baseline_f2=free+m*(x0-temperature)
        baseline_x2=(baseline_f2+g*heat0)/(1.+g*air0)
        base_repay=np.maximum(0.,(min_x2-baseline_x2)*(1.+g*air0)/g)
        next_physical_cap=np.minimum(self.WATER*max(0.,tank-supply),
                                     air0*max(0.,self.DISCHARGE-supply))
        active &= (x0 >= floor+0.008)
        if not np.any(active):
            self.planner_counts["no_recoverable_slack"]+=1
            return None

        floors=self.hvac_id.min_damper
        pmin=self.hvac_id.min_peak
        dm0=(cmd[[z["damper"] for z in u["zones"]]]+1.0)*.5
        commanded_air=self.AIR*peak0*dm0
        change_air = (
            np.allclose(commanded_air,air0,atol=2e-5,rtol=0.)
            and float(commanded_air.sum())<=peak_limit+1e-8
        )
        for _ in range(len(active)+1):
            if change_air:
                # Smallest shared pressure preserving all nontarget flow
                # and the planned partial target-room flow reduction.
                desired=np.where(active,(1.-self.MAX_FLOW_CUT_FRACTION)*air0,air0)
                peak=max(pmin,float(desired.max())/self.AIR)
                if peak>peak0+1e-5:
                    return None
                air=np.maximum(desired,self.AIR*peak*floors)
            else:
                # If cap already binds, touching any damper can change every
                # other room's actual flow. Preserve all air commands exactly.
                peak=peak0
                air=air0.copy()
            need=np.maximum(0.,(floor-free)/g+air*(floor-supply))
            q=np.where(active,np.maximum(need,(1.-self.MAX_COIL_CUT_FRACTION)*q0),q0)
            x1=(free+g*(air*supply+q))/(1.+g*air)
            f2=free+m*(x1-temperature)
            x2=(f2+g*heat0)/(1.+g*air0)
            repay=np.maximum(0.,(min_x2-x2)*(1.+g*air0)/g)
            incremental_repay=np.maximum(0.,repay-base_repay)
            cut=q0-q
            okay=(
                (x1>=min_x1-1e-8)&(x1<=hi-0.08)
                &(x2<=hi-0.08)
                &(q0+repay<=next_physical_cap+1e-8)
                &(incremental_repay<=self.MAX_REPAY_FRACTION*cut)
                &(cut-incremental_repay>=self.MIN_NET_CUT_KW)
                &(q<=q0-self.MIN_CUT_KW)
                &(q<=self.WATER*max(0.,tank-supply)+1e-8)
                &(q<=air*max(0.,self.DISCHARGE-supply)+1e-8)
            )
            rejected=active&~okay
            if not np.any(rejected):
                break
            active &= okay
            if not np.any(active):
                self.planner_counts["no_physical_cut_after_constraints"]+=1
                return None
        else:
            return None

        self.planner_counts["model_incremental_repay_kwh"] += float(incremental_repay[active].sum())/12.0
        if np.any(np.abs(air[~active]-air0[~active])>1e-9):
            raise AssertionError("Warm trim altered nontarget airflow")
        flow=flow0.copy()
        flow[active]=q[active]/(self.WATER*max(0.1,tank-supply))
        if np.any(flow[active]>flow0[active]+1e-7):
            raise AssertionError("Warm trim increased a target normalized water flow")
        dm=air/(self.AIR*peak) if change_air else dm0
        if np.any(dm<floors-1e-6) or np.any(dm>1.0+1e-6):
            return None
        return active,air,flow,peak,dm,x1,q0,q,supply,change_air

    def apply(self,baseline,obs,nominal):
        result=super().apply(baseline,obs,nominal)
        if not self.enable_trim or self.response is None or self.hvac_id is None:
            return result
        r=self.response
        tick=r.steps
        lo,hi=baseline.comfort
        self._process_feedback(tick,lo)
        if self.active_step_range is not None and not self.active_step_range[0]<=tick<=self.active_step_range[1]:
            return result
        self.planner_counts["window_calls"]+=1
        if (self.hvac_id.is_ashp or not (self.ctx_now and self.ctx_soon)
                or self.ctx_empty or self.ctx_eod_off
                or self.day_steps<4 or not (349.5<=self.ctx_tank<=350.0)
                or self.previous_valves is None or not np.any(self.previous_valves>0)):
            self.planner_counts["context_gate_reject"]+=1
            return result
        # Preserve outside-room-state estimate and base water setpoint.
        # All safety-sensitive rooms are held at their original actuator
        # action individually, including rooms in the same emergency AHU.
        c0=result["continuous_action"]
        d0=result["discrete_action"]
        c=c0.copy(); d=d0.copy()
        ai,aa=r.pending
        new_a=aa.copy(); new_i=ai.copy()
        valves=self.previous_valves.copy()
        edits={}
        heat_cut_sum=0.0
        for j,u in enumerate(baseline.ahus):
            if d0[u["run"]]!=1 or not np.isfinite(self.ctx_outdoor[j]):
                continue
            sl=self.slices[id(u)]
            if not np.any(valves[sl]>0):
                continue
            candidate=self._unit(
                u,c0,aa[sl],valves[sl],r.decision_free[sl],r.gain[sl],r.memory[sl],
                r.prev_current[sl],r.last[sl],r.sigma[sl],float(self.ctx_outdoor[j]),
                self.areas[id(u)],self.hvac_id.get_ahu_max_flow(j,emergency=True)*self.AIR_RHO_CP,
                lo,hi,self.next_trim_tick[sl]>tick,self.ctx_tank,
            )
            if candidate is None:
                continue
            mask,air,f,peak,dm,x1,q0,q,supply,change_air=candidate
            if change_air:
                c[u["pressure"]]=float(np.clip(.2*peak**2-1.,-1.,1.))
                for z,opening in zip(u["zones"],dm,strict=True):
                    c[z["damper"]]=float(np.clip(2.*opening-1.,-1.,1.))
            # Preserve observer bookkeeping for all unchanged rooms.
            idx=sl.start+np.flatnonzero(mask)
            new_a[idx]=air[mask]
            new_i[idx]=air[mask]*supply+q[mask]
            valves[idx]=f[mask]
            heat_cut_sum+=float(np.sum(q0[mask]-q[mask]))
            for k,expected in zip(idx,x1[mask],strict=True):
                edits[int(k)]=float(expected)
        if not edits:
            self.planner_counts["no_trim_tick"]+=1
            return result
        _,pressure,openings,_=assemble_global_water([valves])
        indices=[z["valve"] for u in baseline.ahus for z in u["zones"]]
        c[baseline.water_pressure]=pressure
        c[indices]=2.0*openings-1.0
        d[baseline.water_run]=int(np.any(valves>0))
        assert c[baseline.water_supply]==c0[baseline.water_supply]
        r.pending=(new_i,new_a)
        self.previous_valves=self._normalized_flow(c,indices,baseline.water_pressure) if d[baseline.water_run] else None
        self.prev_ahu_cmd_flow=[float(new_a[self.slices[id(u)]].sum())/self.AIR_RHO_CP for u in baseline.ahus]
        for k,expected in edits.items():
            self.next_trim_tick[k]=tick+2
            self.trim_feedback[k]=(tick+2,expected)
        self.planner_counts["applied"]+=1
        self.planner_counts["trimmed_room_steps"]+=len(edits)
        self.planner_counts["model_physical_coil_kwh_removed"] += heat_cut_sum/12.
        self.applied_steps.append(tick)
        return {"continuous_action":c,"discrete_action":d}
