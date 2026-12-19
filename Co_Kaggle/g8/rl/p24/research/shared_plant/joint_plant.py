"""One physical shared hot-water action and inventory accounting across all AHUs.

The heat request for each zone is delivered coil heat in kW, airflow is
kW/K, temperatures are Kelvin. Positive terminal inventory debt is not a
saving. No estimate here uses the hot-water setpoint as measured temperature.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class WaterPlant:
    # VAV coefficient in m³/hour/sqrt(bar), not supply in m³/s.
    kv: float | np.ndarray = 0.108
    max_pressure_bar: float = 20.0
    min_running_pressure_bar: float = 0.00002
    header_resistance: float = 0.0  # bar/(m³/h)^2
    pump_eff: float = 0.98
    heat_capacity_kj_m3_k: float = 4180.0
    tank_m3: float = 1.5
    tank_ua_kw_k: float = 0.006250835775439718
    discharge_k: float = 308.15
    air_rho_cp: float = 1.2 * 1.006
    fan_eff: float = 0.9

    def __post_init__(self):
        if (
            not 0 <= self.min_running_pressure_bar <= self.max_pressure_bar <= 20.0
            or self.max_pressure_bar <= 0.0
            or not 0 < self.pump_eff <= 1 or not 0 < self.fan_eff <= 1
            or not 0 < self.heat_capacity_kj_m3_k < math.inf or not 0 <= self.header_resistance < math.inf
            or not 0 <= self.tank_m3 < math.inf or not 0 <= self.tank_ua_kw_k < math.inf
            or not 280.0 <= self.discharge_k <= 350.0 or not 0 < self.air_rho_cp < math.inf
            or not np.all(np.isfinite(self.kv)) or np.any(np.asarray(self.kv) <= 0)
        ):
            raise ValueError("Invalid shared water plant")


@dataclass(frozen=True)
class WaterAllocation:
    run: bool
    pressure_bar: float
    pressure_command: float
    valve_openings: np.ndarray
    valve_commands: np.ndarray
    flow_m3_s: np.ndarray
    pump_kw: float
    delivered_kw: np.ndarray


@dataclass(frozen=True)
class JointBudget:
    allocation: WaterAllocation
    fan_kw: float
    chiller_kw: float
    pump_kw: float
    delivered_coil_kw: float
    standby_kw: float
    inventory_change_kwh: float
    thermal_minimum_gas_kwh: float
    dumped_inventory_kwh: float
    terminal_tank_k: float
    inventory_deficit_kwh: float
    step_seconds: float

    @property
    def electricity_kwh(self):
        return (self.fan_kw + self.chiller_kw + self.pump_kw) * self.step_seconds / 3600.0

    @property
    def inventory_debited_gas_kwh(self):
        """Conservative comparison includes terminal deficit, if specified."""
        return self.thermal_minimum_gas_kwh + self.inventory_deficit_kwh


def allocate_shared_water(heat_kw, airflow_kw_per_k, inlet_k, tank_effective_k, *, plant=WaterPlant()):
    """Least pump pressure and flow meeting the exact thermal requests.

    Coil i requires flow Q_i = heat_i / [c_p rho (T_water - T_inlet_i)]
    and may not exceed its air-side or discharge temperature limit. For
    desired Q=sum(Q_i), maximize global Kv with each valve proportion fixed
    by Q_i/Q; the first fully open valve fixes the minimum pressure. Header
    loss is nonnegative. Failure returns None rather than clipping away a
    promised heat request.
    """
    heat, air, supply = np.broadcast_arrays(np.asarray(heat_kw,dtype=float),
        np.asarray(airflow_kw_per_k,dtype=float),np.asarray(inlet_k,dtype=float))
    if (heat.ndim != 1 or not heat.size or not math.isfinite(tank_effective_k)
            or not all(np.all(np.isfinite(a)) for a in (heat,air,supply))
            or np.any(heat < -1e-8) or np.any(air < 0)):
        raise ValueError("Expected finite, nonnegative zone duty and airflow vectors")
    heat = np.maximum(0.0,heat)
    gap = tank_effective_k - supply
    head = np.maximum(0.0,np.minimum(tank_effective_k,plant.discharge_k)-supply)
    if np.any(heat > air*head+1e-8):
        return None
    if not np.any(heat > 0):
        z = np.zeros_like(heat)
        return WaterAllocation(False,0.0,-1.0,z,z-1.0,z,0.0,z)
    if np.any((heat > 0) & (gap <= 0)):
        return None
    wanted = np.divide(heat,plant.heat_capacity_kj_m3_k*gap,out=np.zeros_like(heat),where=gap>0)
    kv = np.broadcast_to(np.asarray(plant.kv,dtype=float),heat.shape)
    total = float(wanted.sum())
    h = 3600.0*total
    minimum_p = float(np.max((3600.0*wanted)/kv))**2 + plant.header_resistance*h*h
    if minimum_p > plant.max_pressure_bar + 1e-9:
        return None
    p = max(plant.min_running_pressure_bar,minimum_p)
    p = min(p,plant.max_pressure_bar)
    key = p - plant.header_resistance*h*h
    if key <= 0.0:
        return None
    v = np.clip(3600.0*wanted/(kv*math.sqrt(key)),0.0,1.0)
    total_kv = float((kv*v).sum())
    root = math.sqrt(p/(1.0+total_kv**2*plant.header_resistance))
    measured_flow = v*kv*root/3600.0
    if not np.allclose(measured_flow,wanted,rtol=1e-7,atol=1e-12):
        return None
    delivered = np.minimum(air*head,measured_flow*plant.heat_capacity_kj_m3_k*np.maximum(0.0,gap))
    pump = float(measured_flow.sum()) * p * 100.0 / plant.pump_eff
    return WaterAllocation(True,p,2.0*p/20.0-1.0,v,2.0*v-1.0,measured_flow,pump,delivered)


def assemble_global_water(requests, *, plant=WaterPlant()):
    """Handle exact full-pressure-equivalent valve fractions at zero header loss.

    For a nonzero header use the physical heat-vector API with temperatures
    and room airflow, rather than assuming independent coil requests still
    imply the same head. This compatibility result is useful as a joint
    objective for unchanged P23-style stages.
    """
    if plant.header_resistance != 0.0:
        raise ValueError("Use physical coil heat with nonzero header resistance")
    v = np.concatenate([np.atleast_1d(np.asarray(x,dtype=float)) for x in requests])
    if not np.all(np.isfinite(v)) or np.any((v<0)|(v>1)):
        raise ValueError("Expected valve fractions in [0,1]")
    desired_flow = np.broadcast_to(np.asarray(plant.kv,float),v.shape)*v*math.sqrt(20.0)/3600.0
    pressure = max(plant.min_running_pressure_bar,20*float(v.max())**2) if v.any() else 0.0
    if pressure > plant.max_pressure_bar:
        return None
    command = 2*pressure/20.0 - 1
    openings = v*math.sqrt(20.0/pressure) if pressure > 0 else v
    kw = 100.0*pressure*float(desired_flow.sum())/plant.pump_eff
    return pressure, command, openings, kw


def evaluate_joint(stages,tank_before_k,tank_after_k,outdoor_k,*,plant=WaterPlant(),step_seconds=300,
                   tank_effective_k=None,min_terminal_tank_k=None,strict_terminal=False):
    """Project AHU requests to shared water, then account for physical energy.

    Each stage must expose airflow (or airborne), intercept, supply, peak and
    recirc. For chilled stages also supply chiller_kw. tank_before/tank_after
    are physical states from a forecast/measurement, never commanded values.
    The control-side tank input conservatively defaults to the colder endpoint.
    At most one planned terminal event should add the terminal debit.
    """
    if not stages or step_seconds <= 0 or not all(map(math.isfinite,
            (tank_before_k,tank_after_k,outdoor_k,step_seconds))):
        raise ValueError("No stages or invalid thermal states")
    duties, airflow, inlets = [], [], []
    total_fan = total_chiller = 0.0
    for stage in stages:
        a = np.asarray(getattr(stage,"airflow",getattr(stage,"airborne",None)),dtype=float)
        if a.ndim != 1 or not a.size:
            raise ValueError("Stage is missing room airflow vector")
        q = np.asarray(stage.intercept,dtype=float)-a*stage.supply
        duties.append(q)
        airflow.append(a)
        inlets.append(np.full_like(a,stage.supply))
        if stage.run:
            total_fan += float(a.sum())*200*stage.peak**2*(2-stage.recirc)/(1000*plant.air_rho_cp*plant.fan_eff)
            total_chiller += float(getattr(stage,"chiller_kw",0.0))
    if tank_effective_k is None:
        tank_effective_k = min(tank_before_k,tank_after_k)
    a = allocate_shared_water(np.concatenate(duties),np.concatenate(airflow),np.concatenate(inlets),
                              tank_effective_k,plant=plant)
    if a is None:
        return None
    if min_terminal_tank_k is None:
        min_terminal_tank_k = tank_after_k
    if not math.isfinite(min_terminal_tank_k):
        raise ValueError("Invalid terminal inventory target")
    if strict_terminal and tank_after_k < min_terminal_tank_k - 1e-8:
        return None
    inventory_coeff = plant.tank_m3 * plant.heat_capacity_kj_m3_k / 3600.0
    inventory = inventory_coeff * (tank_after_k-tank_before_k)
    deficit = inventory_coeff * max(0.0,min_terminal_tank_k-tank_after_k)
    # Trapezoidal physical standby, not a simulator bill prediction when
    # tank readings have unusual ordering or a nonphysical source model.
    standby = 0.5 * plant.tank_ua_kw_k * (max(tank_before_k-outdoor_k,0)
                                            + max(tank_after_k-outdoor_k,0))
    coil = float(a.delivered_kw.sum())
    fuel = (coil+standby)*step_seconds/3600.0 + inventory
    return JointBudget(a,total_fan,total_chiller,a.pump_kw,coil,standby,inventory,
                       max(0.0,fuel),max(0.0,-fuel),tank_after_k,deficit,step_seconds)
