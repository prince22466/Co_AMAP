"""Actual FYT replay diagnostics: official meter components and physical support."""
from collections import Counter
import math
import numpy as np


class ResourceCensus:
    def __init__(self):
        self.count=Counter()
        self.kwh=Counter()
        self.by_regime={}
        self.fan_exactflow_ceiling_kwh=0.

    def observe(self,env,policy,info):
        # Post-action only. Do not query or change simulator control inputs.
        hvac=env.building.simulator._hvac
        ah=hvac.air_handler
        ahus=list(ah.ahu_zones_map) if hasattr(ah,'ahu_zones_map') else [ah]
        ar=info.air_handler_reward_infos.values()
        br=info.boiler_reward_infos.values()
        hr=info.heat_pump_reward_infos.values()
        w=dict(
            fan=sum(float(v.blower_electrical_energy_rate) for v in ar),
            compressor=sum(abs(float(v.air_conditioning_electrical_energy_rate)) for v in ar),
            gas=sum(float(v.natural_gas_heating_energy_rate) for v in br),
            pump=sum(float(v.pump_electrical_energy_rate) for v in br)+sum(abs(float(v.pump_electrical_energy_rate)) for v in hr),
            hws_ashp=sum(abs(float(v.electricity_heating_energy_rate)) for v in hr),
        )
        if not all(math.isfinite(z) and z>=0. for z in w.values()):
            raise ValueError(f'unsupported meter value {w!r}')
        f=(info.end_timestamp.ToDatetime()-info.start_timestamp.ToDatetime()).total_seconds()/3_600_000.
        if f != 300./3_600_000.:raise ValueError('unexpected meter interval')
        kwh={k:v*f for k,v in w.items()}
        a=policy.actor
        actual_occupancy=any(float(v.average_occupancy)>0. for v in info.zone_reward_infos.values())
        regime=('now' if a.ctx_now else ('soon' if a.ctx_soon else 'standby'))+('_actual_occ' if actual_occupancy else '_actual_empty')
        self.by_regime.setdefault(regime,Counter()).update(kwh)
        self.kwh.update(kwh)
        self.count.update(['steps',regime])
        if w['gas']>10 and w['compressor']>10:self.count['gas_and_compressor_building_steps']+=1
        if w['compressor']>10 and w['pump']>1:self.count['pump_and_compressor_building_steps']+=1
        if w['compressor']>10:self.count['compressor_steps']+=1
        if w['gas']>10:self.count['gas_steps']+=1
        dct0={str(k):int(v) for k,v in a.decisions.items()}
        for name,value in dct0.items():
            self.count['native_label_total:'+name]=value
        if a.ctx_soon and not a.ctx_now:self.count['native_preopening_actual_occ_steps']+=int(actual_occupancy)
        self.count['rollback_fault_steps']+=int(policy.storage_safety.fault_latched)
        for u in ahus:
            if not u.run_command:continue
            self.count['running_ahu_steps']+=1
            g=[v for v in hvac.vavs.values() if v.air_handler is u]
            if not g:continue
            p=float(u.supply_air_static_pressure_setpoint)
            p_min=float(u._min_supply_air_static_pressure)
            d_max=max(float(v.damper_setting) for v in g)
            # Exact-flow headroom under actual solver source's sqrt(pressure)
            # assumption. Count an optimistic gross fan ceiling, not a candidate.
            target=max(p*d_max*d_max,p_min)
            if p>0. and target<p-1.:
                self.count['exact_flow_pressure_headroom_ahu_steps']+=1
                fan=float(u.compute_intake_fan_energy_rate()+u.compute_exhaust_fan_energy_rate())
                self.fan_exactflow_ceiling_kwh+=fan*max(0.,1.-target/p)*f
            if math.isclose(u.recirculation,u._max_recirculation,abs_tol=1e-6):self.count['recirc_at_cap_running_ahu_steps']+=1
            has_reheat=max(float(v.reheat_valve_setting) for v in g)>1e-6
            if has_reheat:self.count['reheat_running_ahu_steps']+=1
            # This is a true general branch support census but not AHU-level
            # attribution of the building-wide compressor meter.
            if w['compressor']>10 and has_reheat:self.count['reheat_ahu_steps_during_building_compressor']+=1

    def summary(self):
        return dict(counts=dict(self.count),meter_kwh=dict(self.kwh),
                    by_regime_kwh=self.by_regime,
                    gross_exactflow_fan_ceiling_kwh=self.fan_exactflow_ceiling_kwh,
                    scope='Actual official meter decomposition plus optimistic exact-flow fan-pressure headroom from post-step devices. No action change and not measured dollar/carbon savings.')
