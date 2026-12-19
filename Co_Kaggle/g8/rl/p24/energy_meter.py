"""Integrate the local simulator's RewardInfo energy rates, not cost or carbon."""

import math


def _rate(devices, field, *, magnitude=False):
    """Sum a supported meter; empty equipment map is zero, unavailable is None."""
    if devices is None:
        return None
    total = 0.0
    for device in devices.values():
        watts = getattr(device, field, None)
        if watts is None or not math.isfinite(watts) or (watts < 0 and not magnitude):
            return None
        total += abs(watts) if magnitude else watts
    return total


def _duration_seconds(info):
    timestamps = ("start_timestamp", "end_timestamp")
    if hasattr(info, "HasField") and not all(info.HasField(key) for key in timestamps):
        return 0.0
    start, end = (getattr(info, key, None) for key in timestamps)
    if start is None or end is None:
        return 0.0
    return (end.seconds - start.seconds) + (end.nanos - start.nanos) / 1e9


class SimulatorEnergy:
    """Running episode totals in kWh of simulator-accounted gas or electricity.

    These are modeled quantities, not physically verified meter readings. A
    null total means at least one interval or component value was unavailable.
    """

    def __init__(self):
        self.kwh = dict.fromkeys(("gas_boiler", "ashp", "hydronic_pump", "chiller_ac", "fan"), 0.0)

    def update(self, info):
        air = getattr(info, "air_handler_reward_infos", None)
        gas = getattr(info, "boiler_reward_infos", None)
        heat_pump = getattr(info, "heat_pump_reward_infos", None)
        # Match the scorer's sign convention. AC and ASHP reports may be signed.
        boiler_pump = _rate(gas, "pump_electrical_energy_rate")
        ashp_pump = _rate(heat_pump, "pump_electrical_energy_rate", magnitude=True)
        rates = {
            "gas_boiler": _rate(gas, "natural_gas_heating_energy_rate"),
            "ashp": _rate(heat_pump, "electricity_heating_energy_rate", magnitude=True),
            "hydronic_pump": None if None in (boiler_pump, ashp_pump) else boiler_pump + ashp_pump,
            "chiller_ac": _rate(air, "air_conditioning_electrical_energy_rate", magnitude=True),
            "fan": _rate(air, "blower_electrical_energy_rate"),
        }
        seconds = _duration_seconds(info)
        for key, watts in rates.items():
            total = self.kwh[key]
            self.kwh[key] = (total + watts * seconds / 3_600_000
                             if total is not None and watts is not None and seconds > 0 else None)

    def report(self):
        electrical = [v for k, v in self.kwh.items() if k != "gas_boiler"]
        return {**self.kwh, "electric_total": None if None in electrical else math.fsum(electrical)}

