"""Evaluator-only diagnostics; never transmit hidden per-zone labels to Astra."""
def diagnostic_record(info, r):
    """Use actual simulator reward response and raw reward info.
    Power channels are W; actual monetary cost is USD, and carbon uses kg.
    """
    zones={}
    for zid, z in info.zone_reward_infos.items():
        d=max(0.,z.heating_setpoint_temperature-z.zone_air_temperature,
              z.zone_air_temperature-z.cooling_setpoint_temperature)
        shortfall=d/5. if d <= 5 else 1.+((d-5)/5.)**2
        zones[zid]={"average_occupancy":float(z.average_occupancy),
                    "temperature_K":float(z.zone_air_temperature),
                    "lower_K":float(z.heating_setpoint_temperature),
                    "upper_K":float(z.cooling_setpoint_temperature),
                    "deviation_K":float(d),"shortfall_at_5K_reference":float(shortfall)}
    return {"normalized_unweighted":{"discomfort":-float(r.normalized_productivity_regret),
              "energy":float(r.normalized_energy_cost),"carbon":float(r.normalized_carbon_emission)},
            "raw_cost_USD":{"electricity":float(r.electricity_energy_cost),"gas":float(r.natural_gas_energy_cost)},
            "raw_carbon_kg":float(r.carbon_emitted),
            "ahu_power_W":{k:{"blower_electric":float(v.blower_electrical_energy_rate),
                              "conditioning_electric":float(v.air_conditioning_electrical_energy_rate)}
                           for k,v in info.air_handler_reward_infos.items()},
            "boiler_power_W":{k:{"pump_electric":float(v.pump_electrical_energy_rate),
                                "heating_gas":float(v.natural_gas_heating_energy_rate)}
                              for k,v in info.boiler_reward_infos.items()},
            "heat_pump_power_W":{k:{"pump_electric":float(v.pump_electrical_energy_rate),
                                   "heating_electric":float(v.electricity_heating_energy_rate)}
                                 for k,v in info.heat_pump_reward_infos.items()},
            "zones":zones}
