"""Read-only per-step boiler/coil energy balance and same-service relaxation.
No extra calls to temperature sensors (one has stateful behavior). No candidate actions.
"""
from collections import Counter
import numpy as np
import math
class Census:
    def __init__(self,env,names):
        from smart_buildings.smart_control.simulator import constants as K
        self.K=K;self.rows=[];self.actual={};self.last_src=None;self.ret={};self.extra=None
        sim=env.building.simulator; h=sim._hvac; self.f=sim
        for vid in sim._coupled_vavs:
            v=h.vavs[vid]; a=v.air_handler; old=v.compute_reheat_energy_rate
            def coil(ts,tw,old=old,vid=vid,v=v,a=a):
                q=old(ts,tw); self.actual[vid]=(float(q),float(ts),float(tw),float(v.flow_rate_demand),float(v._max_discharge_air_temperature),a);return q
            v.compute_reheat_energy_rate=coil
            if id(a) in self.ret:continue
            self.ret[id(a)]=None;old_a=a.get_supply_air_temp
            def supply(rt,ot,old=old_a,a=a):
                value=old(rt,ot); self.ret[id(a)]=(float(rt),float(ot),float(a.recirculation),float(value)); return value
            a.get_supply_air_temp=supply
        conv=sim.building.apply_convection
        def before_convection(*args,**kwargs):
            dz=np.asarray(sim._air_side_sensed.T@sim.building.temp.reshape(-1)).reshape(-1); sums=Counter();sums['sample_n']=1
            for i,vid in enumerate(sim._coupled_vavs):
                if vid not in self.actual:continue
                q,s,tw,F,D,a=self.actual[vid];rt,o,r,ss=self.ret[id(a)];assert abs(ss-s)<1e-8
                A=self.K.AIR_DENSITY*self.K.AIR_HEAT_CAPACITY*F;tr=float(dz[i]);air=A*(s-tr);net=q+air
                sums.update(dict(coil_W=q,air_stream_W=air,net_HVAC_W=net))
                # True thermodynamic ceiling for fixed NEW-temperature solution at
                # original flow conductance and coil heat. This relaxation permits
                # lower airflow, ignores damper floors/shared limits/ventilation.
                pure=(abs(s-(r*rt+(1-r)*o))<1e-7 and tr>s and q>=0 and A>0)
                if not pure:continue
                ceiling=min(tw,D);gap=ceiling-tr
                amin=(max(0.,net/gap) if net>0 and gap>0 else A if net>0 else max(0.,-net/(tr-s)))
                amin=min(A,amin);save=min(q,max(0.,(A-amin)*(tr-s)))
                # Tighter relaxation: room outdoor-air volume unchanged + reduced
                # total flow; unchanged outdoor/return temperature. AHU mixed inlet
                # changes with the outdoor fraction; no per-case switch allowed.
                # Net Q=coil + (A-Aout)(Treturn-Troom)+Aout(Tout-Troom), so
                # reducing recirc flow can save heat ONLY if Troom exceeds return.
                # Ignore actuator/gateway caps and shared recirc coupling (optimistic).
                afixed=max(A*(1-r), max(0.,net/gap) if net>0 and gap>0 else A if net>0 else 0.)
                rmax=float(a._max_recirculation); floormax=(A*(1-r)/(1-rmax) if rmax<1. else float(a.max_air_flow_rate)*self.K.AIR_DENSITY*self.K.AIR_HEAT_CAPACITY)
                # Also allow flow to grow (only if recirculation headroom
                # allows this at fixed fresh-air volume). Useful for cold zones
                # with warmer return air. Cannot save more than existing coil.
                keep=min(q,max(max(0.,A-afixed)*max(0.,tr-rt),max(0.,floormax-A)*max(0.,rt-tr)))
                sums.update(dict(heating_coil_W=q,coil_at_recirc_cap_W=q if abs(r-rmax)<1.e-6 else 0.,entrained_cold_air_load_W=-air,optimistic_same_inlet_vent_free_W=save,optimistic_preserve_each_vent_W=keep))
            self.extra=dict(sums);self.actual.clear();return conv(*args,**kwargs)
        sim.building.apply_convection=before_convection
        src=h.hot_water_system._heat_source;old=src.compute_thermal_energy_rate
        def fuel(ret,o,F):
            val=old(ret,o,F);s=max(src._supply_water_temperature_setpoint,ret);wK=self.K.WATER_HEAT_CAPACITY*self.K.WATER_DENSITY
            flow=wK*F*(s-ret);leak=src.compute_thermal_dissipation_rate(s,o);dt=src._last_step_duration.total_seconds();store=wK*src._water_capacity*src._step_tank_temperature_change/dt if dt>0 else 0.;raw=flow+leak+store
            assert abs(val-max(0.,raw))<1e-6;self.last_src=dict(fuel_W=val,loop_flow_W=flow,tank_loss_W=leak,storage_change_W=store,gas_floor_W=max(0.,-raw));return val
        src.compute_thermal_energy_rate=fuel
    def add(self,info,terms,meters):
        from datetime import timezone
        assert self.extra is not None and self.last_src is not None; p=info.start_timestamp.ToDatetime(tzinfo=timezone.utc);a=self.extra|self.last_src;assert abs(a['fuel_W']/12000.-meters['gas'])<2e-6*max(1.,meters['gas']);a['flow_minus_coil_W']=a['loop_flow_W']-a.get('coil_W',0.);a['official_meter_error_abs_W']=abs(a['fuel_W']-12000*meters['gas']); self.rows.append((p,sum(float(v.average_occupancy) for v in info.zone_reward_infos.values())>0,a));self.extra=None;self.last_src=None
    def report(self):
        rt=self.rows;dates=np.array([r[0].date() for r in rt]);occ=np.array([r[1] for r in rt]);out={}
        regions={'all':np.ones(len(rt),bool),'preopening_65_to_180_min':np.zeros(len(rt),bool),'occupied_opening_60_min':np.zeros(len(rt),bool)}
        for d in np.unique(dates):
            times=np.where(dates==d)[0];occ_t=times[occ[times]]
            if len(occ_t):
                dt=times-occ_t[0];regions['preopening_65_to_180_min'][times]=(dt>=-36)&(dt<=-13);regions['occupied_opening_60_min'][times]=(dt>=0)&(dt<12)
        for lab,mask in regions.items():
            sums=Counter()
            for i in np.flatnonzero(mask):sums.update(rt[i][2]);
            out[lab]={k.removesuffix('_W')+'_kWh':v/12000. for k,v in sums.items() if k.endswith('_W')};out[lab]['intervals']=int(mask.sum());
            m=out[lab];assert abs(m['fuel_kWh']-sum(m.get(k+'_kWh',0) for k in ('loop_flow','tank_loss','storage_change','gas_floor')))<1e-6
        return out
