"""Evaluator-only strict tank energy-balance variant. The stock simulator is
unchanged on disk. A fixed start-of-interval tank state serves the coils;
charging, coil extraction and standby dissipation update the state once per
five-minute interval. No negative gas and no free heat dump."""
import math
import pandas as pd
from smart_buildings.smart_control.simulator import boiler, smart_device, simulator_flexible_floor_plan
from smart_buildings.smart_control.utils import constants

def tank_step(T,setpoint,ambient,coil_W,dt,C,UA,rate_K_min,enabled):
    """Explicit enthalpy balance, W and J/K. Coil transfer may be signed."""
    assert all(map(math.isfinite,(T,setpoint,ambient,coil_W,dt,C,UA,rate_K_min)))
    assert dt>0 and C>0 and UA>=0 and rate_K_min>=0
    loss=UA*max(0.,T-ambient)
    need=C*(setpoint-T)/dt+coil_W+loss
    charge=max(0.,min(C*rate_K_min/60.,need)) if enabled else 0.
    nxt=T+dt*(charge-coil_W-loss)/C
    residual=C*(nxt-T)-dt*(charge-coil_W-loss)
    return nxt,charge,loss,residual

def install(mode):
    """Instrument stock or conserved dynamic tank, never patch policy."""
    assert mode in ('stock','balanced','meter')
    B=boiler.Boiler; S=simulator_flexible_floor_plan.SimulatorFlexibleGeometries
    original_temp=B._set_current_temperature
    original_compute=B.compute_thermal_energy_rate
    original_execute=S.execute_step_sim
    original_return=S._calculate_return_water_temperature_from_reheat
    original_reset=B.reset
    def reset(b):
        original_reset(b)
        b._a5_last=None;b._a5_coil=0.
    B.reset=reset
    if mode=='balanced':
        def no_native_slew(b):
            # Stored temperature is committed only by the step transaction.
            return None
        B._set_current_temperature=no_native_slew
    def ret(s,total_reheat_w,coil_entering_air_temps):
        b=s._hvac.hot_water_system._heat_source
        if isinstance(b,B):b._a5_coil=float(total_reheat_w)
        return original_return(s,total_reheat_w,coil_entering_air_temps)
    S._calculate_return_water_temperature_from_reheat=ret
    def execute(s):
        h=s._hvac.hot_water_system;b=h._heat_source
        if not isinstance(b,B):return original_execute(s)
        start=float(b._current_temperature);target=float(b._supply_water_temperature_setpoint)
        ambient=float(s._weather_controller.get_current_temp(s._current_timestamp))
        dt=float(s._time_step_sec)
        C=constants.WATER_HEAT_CAPACITY*constants.WATER_DENSITY*b._water_capacity
        # The exact simulator cylindrical loss coefficient; avoid hidden parameters in policy.
        UA=float(b.compute_thermal_dissipation_rate(ambient+1.,ambient))
        b._a5_coil=0.
        original_execute(s)
        if mode=='balanced':
            enabled=(b.run_command==smart_device.RunStatus.ON)
            end,charge,loss,err=tank_step(start,target,ambient,b._a5_coil,dt,C,UA,b._heating_rate,enabled)
            b._current_temperature=end;b._step_tank_temperature_change=end-start;b._last_step_duration=pd.Timedelta(dt,unit='s')
            b._a5_last={'start_K':start,'end_K':end,'target_K':target,'ambient_K':ambient,'coil_W':b._a5_coil,'charge_W':charge,'loss_W':loss,'dump_W':0.,'residual_J':err,'capacity_J_K':C,'UA_W_K':UA,'run':bool(enabled),'flow_m3_s':float(h.total_flow_rate),'pump_W':float(h.compute_pump_power())}
        else:
            # At the end-of-tick gateway observation the stock sensor advances.
            # Stock diagnostic fields are finalized when the reward meter runs.
            b._a5_last={'start_K':start,'end_K':float(b._current_temperature),'target_K':target,'ambient_K':ambient,'coil_W':b._a5_coil,'capacity_J_K':C,'UA_W_K':UA,'run':bool(b.run_command==smart_device.RunStatus.ON),'flow_m3_s':float(h.total_flow_rate),'pump_W':float(h.compute_pump_power()),'dt':dt}
    S.execute_step_sim=execute
    def compute(b,return_water_temp,outside_temp,total_flow_rate):
        z=b._a5_last
        if mode=='balanced' and z is not None:return z['charge_W']
        stock=float(original_compute(b,return_water_temp,outside_temp,total_flow_rate))
        if z is None:return stock
        z['end_K']=float(b._current_temperature)
        loss=b.compute_thermal_dissipation_rate((z['start_K']+z['end_K'])/2.,z['ambient_K'])
        raw=z['capacity_J_K']*(z['end_K']-z['start_K'])/z['dt']+z['coil_W']+loss
        # Meter-only correction declares any forced cooling as an explicit heat
        # dump rather than letting it offset more gas than was physically used.
        z.update(stock_charge_W=stock,charge_W=max(0.,raw),loss_W=float(loss),
                 dump_W=max(0.,-raw),residual_J=0.)
        return z['charge_W'] if mode=='meter' else stock
    B.compute_thermal_energy_rate=compute
    return B
