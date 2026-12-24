"""Passive offline tank labels from the existing pinned stock simulator.

This helper is deliberately NOT deployment code. Never pass its emitted
labels to the controller or use an observation / occupancy truth API.
Wrap exactly the native calls made during a single existing env.step:
- actual water/air temperatures and raw/delivered reheat from every VAV;
- native boiler return temperature, total flow, ambient, command and
  official thermal meter at reward time.
Read stored pre/post water state directly; the boiler supply sensor getter
mutates temperature and is therefore NEVER called. No extra simulation,
sensor polling, random draw, reward call, or policy action. Shell dissipation
uses the pinned published cylinder equation on the actual temperature
midpoint for a *physical source-heat proxy*, not the official meter.
"""
import math
import numpy as np

WATER_RHO=1000.0
WATER_CP=4180.0
SCALAR_KEYS=(
 'physical_tank_pre_K','physical_tank_post_K','physical_water_target_K',
 'physical_outdoor_K','physical_water_return_K','physical_total_water_flow_m3_s',
 'physical_raw_coil_heat_W','physical_delivered_coil_heat_W',
 'physical_water_balance_heat_W','physical_water_balance_error_W',
 'physical_raw_coil_kwh','physical_delivered_coil_kwh',
 'physical_shell_kwh','physical_signed_inventory_delta_kwh',
 'physical_source_heat_proxy_kwh','physical_floor_cooling_release_residual_kwh',
 'physical_positive_tank_warmup_kwh','physical_tank_cooling_release_kwh',
 'physical_inventory_capacity_kwh_per_K',
 'official_native_thermal_meter_kwh','official_reward_thermal_meter_kwh',
 'official_target_flow_heat_kwh','official_target_shell_kwh',
 'official_signed_meter_inventory_kwh','official_floor_residual_kwh',
 'official_minus_physical_proxy_kwh','official_hydronic_pump_kwh',
 'physical_max_coil_pre_tank_error_K','physical_room_flow_sum_error_m3_s',
)
ROOM_KEYS=(
 'physical_room_raw_coil_W','physical_room_delivered_coil_W',
 'physical_room_supply_K','physical_room_coil_input_water_K',
 'physical_room_airflow_m3_s','physical_room_outdoor_airflow_m3_s',
 'physical_room_water_flow_m3_s',
)


def _require(cond,msg):
    if not cond: raise ValueError(msg)


def _finite(*v):
    return all(math.isfinite(float(x)) for x in v)


def _seconds(duration):
    return float(duration.total_seconds())


def _reward_seconds(info):
    a,z=info.start_timestamp,info.end_timestamp
    return float(z.seconds-a.seconds)+(z.nanos-a.nanos)/1e9


class TankPhysicalCapture:
    """One gas-tank simulation instance with exact ordered room mapping.

    Call before_step(physical_gateway_tank_K=...) *after* action selection,
    once; env.step(action) as usual; after_step(info) once. Returns scalar
    float values and float64 arrays of length R in supplied ordered room names.
    No extra policy interaction or scorer calls. Stop on unsupported/missing
    observation rather than silently fabricating a label. restore() removes
    wrappers before closing environment.
    """
    def __init__(self,env,room_names):
        self.sim=env.building.simulator
        self.hws=self.sim.hvac.hot_water_system
        self.plant=self.hws._heat_source
        self.room_names=tuple(map(str,room_names))
        _require(bool(self.room_names) and len(set(self.room_names))==len(self.room_names),'invalid ordered rooms')
        _require(bool(getattr(self.plant,'_has_tank',False)) and hasattr(self.plant,'_current_temperature'),
                 'physical tank collector requires supported stock boiler')
        p=self.plant
        self.C=float(p._water_capacity)*WATER_RHO*WATER_CP/3.6e6
        length,radius,thick,conduct,conv=map(float,(p._tank_length,p._tank_radius,
            p._insulation_thickness,p._insulation_conductivity,p._convection_coefficient))
        _require(_finite(self.C,length,radius,thick,conduct,conv) and min(self.C,length,radius,thick,conduct,conv)>0.,
                 'unsupported stock tank geometry')
        outer=radius+thick
        self.UA_W_per_K=2.*math.pi*length/(math.log(outer/radius)/conduct+1./(conv*outer))
        self.vavs={}
        for vid,v in self.sim.hvac.vavs.items():
            zs=tuple(map(str,self.sim.hvac.get_zones_for_vav(vid)))
            _require(len(zs)==1 and zs[0] not in self.vavs,'physical labels require one VAV per mapped room')
            self.vavs[zs[0]]=v
        _require(set(self.vavs)==set(self.room_names),'solver/gateway room mapping differs')
        self.original_coils={};self.original_meter=p.compute_thermal_energy_rate
        self.pending=False;self.frames={};self.meters=[];self.pre=None
        for room in self.room_names:
            v=self.vavs[room];original=v.compute_reheat_energy_rate;self.original_coils[room]=original
            def wrapped(supply_air_temp,input_water_temp,_room=room,_v=v,_native=original):
                # Native compute executes exactly once and returns unchanged.
                q=_native(supply_air_temp,input_water_temp)
                if self.pending:
                    _require(_room not in self.frames,'duplicate native VAV coil call')
                    contributes=bool(_v.damper_setting>0. and _v.max_air_flow_rate>0.)
                    air=float(_v.flow_rate_demand)
                    # These are pure algebra over already set VAV/HWS demand
                    # state; never call mutable tank or weather sensor.
                    water=float(_v._reheat_flow_rate())
                    outdoor=air*(1.-float(_v.air_handler.recirculation))
                    self.frames[_room]=(float(q),float(q) if contributes else 0.,
                        float(supply_air_temp),float(input_water_temp),air,outdoor,water)
                return q
            v.compute_reheat_energy_rate=wrapped
        native=self.original_meter
        def meter(return_water_temp,outside_temp,total_flow_rate):
            # Capture state at the actual meter call, before native code;
            # official thermal formula uses command rather than actual tank.
            target=float(p._supply_water_temperature_setpoint)
            dt=_seconds(p._last_step_duration)
            inventory_delta=float(p._step_tank_temperature_change)
            q=native(return_water_temp,outside_temp,total_flow_rate)
            if self.pending:
                self.meters.append((float(return_water_temp),float(outside_temp),
                    float(total_flow_rate),target,dt,inventory_delta,float(q)))
            return q
        p.compute_thermal_energy_rate=meter

    def before_step(self,physical_gateway_tank_K=None):
        _require(not self.pending,'previous physical observation not reconciled')
        self.pre=float(self.plant._current_temperature)
        _require(math.isfinite(self.pre) and 310.-1e-4<=self.pre<=350.+1e-4,'invalid physical pre-tank')
        if physical_gateway_tank_K is not None:
            measured=float(physical_gateway_tank_K)
            _require(math.isfinite(measured) and abs(self.pre-measured)<=2.*float(np.spacing(np.float32(350.))),
                     'stored physical pre-tank differs from public gateway')
        self.frames.clear();self.meters.clear();self.pending=True

    def after_step(self,info):
        _require(self.pending,'missing physical pre-step snapshot')
        try:
            return self._finish(info)
        finally:
            self.pending=False

    def _finish(self,info):
        _require(set(self.frames)==set(self.room_names),'missing native coil labels')
        _require(len(self.meters)==1,'native reward boiler thermal call count differs')
        duration=_reward_seconds(info)
        _require(math.isclose(duration,300.,rel_tol=0.,abs_tol=1e-9),'expected pinned five-minute duration')
        scale=duration/3.6e6
        post=float(self.plant._current_temperature)
        values=np.asarray([self.frames[r] for r in self.room_names],dtype=np.float64)
        _require(values.shape==(len(self.room_names),7) and np.isfinite(values).all(),'invalid room thermal label')
        raw,deliver,sup,coil_t,air,out_air,room_water=values.T
        _require(np.all(air>=0.) and np.all(out_air>=0.) and np.all(out_air<=air) and np.all(room_water>=0.),
                 'invalid measured flow')
        ret,outside,flow,target,meter_dt,meter_delta,native_W=self.meters[0]
        _require(_finite(post,ret,outside,flow,target,meter_dt,meter_delta,native_W) and
                 310.-1e-4<=post<=350.+1e-4 and 310.-1e-4<=target<=350.+1e-4 and
                 flow>=0. and native_W>=0. and meter_dt>=0.,'invalid native physical boiler meter')
        _require(abs(target-float(self.plant._supply_water_temperature_setpoint))<=1e-9,'boiler command changed during meter')
        max_t_err=float(np.max(np.abs(coil_t-self.pre)))
        _require(max_t_err<=2.*float(np.spacing(np.float32(350.))),'pre-coil physical tank changed during native coil calculation')
        raw_W=math.fsum(map(float,raw));delivered_W=math.fsum(map(float,deliver))
        flow_error=math.fsum(map(float,room_water))-flow
        _require(math.isclose(math.fsum(map(float,room_water)),flow,rel_tol=1e-8,abs_tol=1e-8),
                 'native per-room and total water flow disagree')
        water_W=WATER_CP*WATER_RHO*flow*(self.pre-ret)
        balance_error=raw_W-water_W
        _require(math.isclose(raw_W,water_W,rel_tol=1e-7,abs_tol=1e-4),
                 'native raw coil and pre-tank return heat disagree')
        # Physical source heat proxy, not an actual meter. Inferred cooling
        # release residual is not a measured additional environmental sink.
        raw_kwh=raw_W*scale;delivered_kwh=delivered_W*scale
        shell=self.UA_W_per_K*max(0.,.5*(self.pre+post)-outside)*scale
        delta=self.C*(post-self.pre)
        net=raw_kwh+shell+delta
        physical=max(0.,net);floor_residual=physical-net
        # Separate official command-target heat ledger, exactly mirroring
        # published boiler arithmetic and its nonnegative floor.
        supply_meter=max(target,ret)
        official_flow=WATER_CP*WATER_RHO*flow*(supply_meter-ret)*scale
        official_shell=self.UA_W_per_K*max(0.,supply_meter-outside)*scale
        official_delta=(self.C*meter_delta*duration/meter_dt) if meter_dt>0. else 0.
        official_unfloored=official_flow+official_shell+official_delta
        official_proxy=max(0.,official_unfloored)
        official_native=native_W*scale
        _require(math.isclose(official_proxy,official_native,rel_tol=1e-7,abs_tol=1e-7),
                 'native official command-target heat ledger mismatch')
        meters=info.boiler_reward_infos
        _require(len(meters)==1,'missing or ambiguous native reward gas meter')
        meter=next(iter(meters.values()))
        official_reward=float(meter.natural_gas_heating_energy_rate)*scale
        pump=float(meter.pump_electrical_energy_rate)*scale
        _require(_finite(official_reward,pump) and official_reward>=0. and pump>=0. and
                 math.isclose(official_reward,official_native,rel_tol=1e-6,abs_tol=1e-6),
                 'official reward and native thermal meter disagree')
        scalar=(self.pre,post,target,outside,ret,flow,raw_W,delivered_W,water_W,balance_error,
                raw_kwh,delivered_kwh,shell,delta,physical,floor_residual,max(0.,delta),max(0.,-delta),self.C,
                official_native,official_reward,official_flow,official_shell,official_delta,
                official_proxy-official_unfloored,official_native-physical,pump,max_t_err,flow_error)
        result={k:float(v) for k,v in zip(SCALAR_KEYS,scalar)}
        _require(len(result)==len(SCALAR_KEYS),'scalar physical schema mismatch')
        result.update({k:v.copy() for k,v in zip(ROOM_KEYS,(raw,deliver,sup,coil_t,air,out_air,room_water))})
        return result

    def restore(self):
        _require(not self.pending,'cannot restore mid-step')
        self.plant.compute_thermal_energy_rate=self.original_meter
        for room,fn in self.original_coils.items():
            self.vavs[room].compute_reheat_energy_rate=fn

