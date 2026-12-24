"""Frozen room occupancy observation/label contract for learning a causal inference model."""
ROOM_FEATURES=(
 'measured_K','delta_measured_K','innovation_kW','innovation_centered_kW','stable',
 'gain_K_per_kW','thermal_memory','prediction_sigma_K','current_pred_K','idle_pred_K',
 'slab_K','slab_coupling','ua_env','slab_gap_K','response_last_power_kW',
 'observed_intercept_kW','observed_conductance_kW_per_K','observed_net_kW',
 'pending_intercept_kW','pending_conductance_kW_per_K','pending_net_kW',
 'outdoor_K','area_cells','wall_exposure','ahu_area_fraction',
 'previous1_damper_cmd','previous1_valve_cmd','previous1_ahu_run','previous1_ahu_sat_cmd',
 'previous1_ahu_pressure_cmd','previous1_ahu_recirc_cmd','previous1_water_run','previous1_water_temp_cmd',
 'previous1_water_pressure_cmd','previous2_damper_cmd','previous2_valve_cmd','previous2_ahu_run',
 'previous2_ahu_sat_cmd','previous2_ahu_pressure_cmd','previous2_ahu_recirc_cmd','previous2_water_run',
 'previous2_water_temp_cmd','previous2_water_pressure_cmd')
GLOBAL_FEATURES=(
 'headcount_gateway','headcount_delta','schedule_now','schedule_soon','clock_hour','weekday',
 'measured_tank_K','inferred_room_cap','observed_peak_people','num_rooms','day_steps',
 'hours_until_next_occupancy','skip_adapt','thermal_steps','comfort_low_K','comfort_high_K',
 'prior_action_count','headcount_raw')
