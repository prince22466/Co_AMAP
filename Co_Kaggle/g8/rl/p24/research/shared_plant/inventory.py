"""Evaluator-only modeled sensible heat inventory; all reads are side-effect-free."""
import numpy as np

REFERENCE_K = 294.0

def inventory_kwh(simulator, reference_k=REFERENCE_K):
    """Evaluator-only sensible inventory in kWh above reference, no state writes.

    Pass the actual SimulatorFlexibleGeometries (env.building.simulator).
    Report at matched pre-action/final points under candidate and comparator.
    Reading boiler._current_temperature avoids re-running its sensor updater.
    Use separate air/wall, slab and tank inventories; equal total inventory alone
    does not establish per-room thermal readiness.
    """
    from smart_buildings.smart_control.simulator.finite_difference_solver import get_interior_mass_terms

    b, solver = simulator.building, simulator._solver
    cv = solver._solved
    cv_capacity = solver._capacitance_rate * simulator.time_step_sec
    cv_temp = np.asarray(b.temp, dtype=float).ravel()[cv]
    mass_capacity = np.zeros_like(cv_capacity)
    if b.interior_mass is not None:
        cap, _ = get_interior_mass_terms(b.interior_mass, solver._horizontal,
                                         solver._vertical, b.floor_height_cm / 100.0)
        mass_capacity = np.asarray(cap, dtype=float).ravel()[cv]
    boiler = simulator.hvac.hot_water_system._heat_source
    tank_capacity = 1000.0 * 4180.0 * boiler._water_capacity if boiler._has_tank else 0.0
    jperkwh = 3.6e6
    return {
        "reference_k": reference_k,
        "cvs": float(np.dot(cv_capacity, cv_temp - reference_k) / jperkwh),
        "interior_mass": float(np.dot(mass_capacity, solver._mass_temp - reference_k) / jperkwh),
        "tank": float(tank_capacity * (boiler._current_temperature - reference_k) / jperkwh),
        "cvs_kwh_per_k_uniform": float(cv_capacity.sum() / jperkwh),
        "interior_mass_kwh_per_k_uniform": float(mass_capacity.sum() / jperkwh),
        "tank_kwh_per_k": tank_capacity / jperkwh,
    }


