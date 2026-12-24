"""Read-only evaluator diagnostics of actual per-room HVAC service.

Flexible-floor simulator computes reheat and settles airside power implicitly;
the old Vav.output path is not used. Capture actual native return values and
the exact post-solve airside dot product, never poll a mutable water sensor.
"""
import math
import hashlib
import struct
import numpy as np


class ServiceCapture:
    def __init__(self,env):
        self.sim=env.building.simulator; self.by_id={}; self.rooms={}
        for vid,v in self.sim.hvac.vavs.items():
            zz=self.sim.hvac.get_zones_for_vav(vid)
            if len(zz)!=1:raise ValueError('This fixed benchmark requires one VAV per zone')
            z=zz[0]
            if z in self.rooms:raise ValueError('Ambiguous VAV-to-room assignment')
            self.by_id[vid]=z;self.rooms[z]=v
            native=v.compute_reheat_energy_rate
            def wrapped(*a,_native=native,_z=z,_v=v,**kw):
                power=_native(*a,**kw)
                # Same active damping condition used by the native flexible solver.
                active=_v.damper_setting>0. and _v.max_air_flow_rate>0.
                flow=float(_v.flow_rate_demand) if active else 0.
                outdoor=flow*(1.-float(_v.air_handler.recirculation))
                coil=float(power) if active else 0.
                self.coils[_z]=(flow,outdoor,coil)
                return power
            v.compute_reheat_energy_rate=wrapped
        native_solver=self.sim.finite_differences_timestep
        def solver(*args,**kwargs):
            result=native_solver(*args,**kwargs)
            c,tin=kwargs.get('air_side_conductance'),kwargs.get('supply_temperature')
            if c is not None and tin is not None:
                q=c*(tin-self.sim._air_side_sensed.T @ self.sim.building.temp.reshape(-1))
                self.air={self.by_id[vid]:float(q[i]) for i,vid in enumerate(self.sim._coupled_vavs)}
            return result
        self.sim.finite_differences_timestep=solver
        self.clear()
    def clear(self):self.coils={};self.air={}
    def snapshot(self):
        if set(self.coils)!=set(self.rooms) or set(self.air)!=set(self.rooms):raise ValueError('Missing actual delivered room service')
        out={z:(*self.coils[z],self.air[z]) for z in self.rooms}
        if any(not all(math.isfinite(x) for x in v) or v[0]<0 or v[1]<0 or v[1]>v[0] for v in out.values()):
            raise ValueError('Invalid native delivered service')
        return out


def service_counters(policy):
    if hasattr(policy,"storage_safety"): return policy.storage_safety.report()
    a=policy.actor
    names=('join_floor_steps','join_wait_steps','join_denied_steps','join_active_gap_steps',
           'join_max_active_gap_K','join_unverified_steps','join_max_floor_K')
    # Baseline has no such extension. Do not invent counts for a different model.
    if not hasattr(a,'join_active_gap_steps'):return None
    d={k:getattr(a,k) for k in names}
    return {**d,'join_events':list(a.join_events)}
