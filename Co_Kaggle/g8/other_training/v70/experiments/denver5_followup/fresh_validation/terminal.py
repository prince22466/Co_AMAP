"""Run an unchanged benchmark with evaluator-only initial/final thermal diagnostics.

Use instead of run.py, with exactly the same CLI. No additional reward, sensor,
reset, physical step, or candidate call is issued. Writes terminal.json beside
receipt.json; non-storage plants have no thermal tank credit by definition.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(env):
    plant = env.building.simulator.hvac.hot_water_system._heat_source
    # Boiler.supply_water_temperature_sensor calls a state-updating setter.
    # Read stored state, NOT that property. Air-source heat pumps have no tank.
    gas_boiler = hasattr(plant, "_has_tank")
    has_storage = bool(plant._has_tank) if gas_boiler else False
    if not gas_boiler and type(plant).__name__ != "AirSourceHeatPump":
        raise RuntimeError(f"Unknown thermal plant: {type(plant).__name__}")
    water = float(plant._current_temperature) if has_storage else None
    if water is not None and not math.isfinite(water):
        raise ValueError("Invalid thermal inventory")
    # Use the shipped boiler-specific inventory helper, which accesses settled
    # arrays directly. No tank/boiler inventory is inferred for an ASHP.
    if gas_boiler:
        from Co_Kaggle.g8.rl.p24.research.shared_plant.inventory import inventory_kwh
        inv = inventory_kwh(env.building.simulator)
    else:
        inv = None
    return {"heat_source": type(plant).__name__, "tank_present": has_storage,
            "tank_K": water, "sensible_inventory_kwh_above_294K": inv}


def zone_state(info):
    zone = {}
    for key, v in sorted(info.zone_reward_infos.items()):
        zone[key] = {"temp_K": float(v.zone_air_temperature), "occupants": float(v.average_occupancy),
                     "lower_K": float(v.heating_setpoint_temperature), "upper_K": float(v.cooling_setpoint_temperature)}
    if not zone or not all(math.isfinite(x) for r in zone.values() for x in r.values()):
        raise ValueError("Missing or non-finite final room state")
    return zone


def install_native_hooks(env, out, *, extra):
    reset_native, reward_native, close_native = env.reset, env.get_reward_info_and_response, env.close
    st = {}
    def reset(*args, **kwargs):
        result = reset_native(*args, **kwargs)
        st.clear()
        st.update(start=snapshot(env), last=None, native_rewards=0)
        return result
    def reward(*args, **kwargs):
        pair = reward_native(*args, **kwargs)
        if 'native_rewards' in st:
            st['last'] = pair[0]
            st['native_rewards'] += 1
        return pair
    def close(*args, **kwargs):
        if st.get('last') is None:
            raise RuntimeError("No native reward to audit")
        data = {**extra, "start": st["start"], "end": snapshot(env),
                "last_utc": st["last"].end_timestamp.ToJsonString(),
                "last_rooms": zone_state(st["last"]), "native_reward_count": st["native_rewards"]}
        result = close_native(*args, **kwargs)
        from run import writeout
        writeout(out / 'terminal.json', data)
        return result
    env.reset, env.get_reward_info_and_response, env.close = reset, reward, close
    return env


def run_terminal():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args, _ = parser.parse_known_args()
    for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[v] = '1'
    repo = args.repo.resolve()
    data = repo / 'Co_Kaggle/g8/competition_material/Data'
    out = args.out.resolve()
    sys.path[:0] = [str(repo), str(data)]
    from smart_buildings import evaluate
    source = repo / 'Co_Kaggle/g8/rl/p24/research/shared_plant/inventory.py'
    profile = {'terminal_wrapper_sha256': sha(Path(__file__)), 'inventory_code_sha256': sha(source),
               'benchmark_sha256': sha(HERE / 'run.py')}
    factory = evaluate.load_hybrid_environment
    def load(*a, **k):
        return install_native_hooks(factory(*a, **k), out, extra=profile)
    evaluate.load_hybrid_environment = load
    try:
        runpy.run_path(str(HERE / 'run.py'), run_name='__main__')
    finally:
        evaluate.load_hybrid_environment = factory
    # Only attach identity after successful completion by the independent runner.
    receipt = json.loads((out / 'receipt.json').read_text())
    terminal = json.loads((out / 'terminal.json').read_text())
    if receipt['steps'] != terminal['native_reward_count']:
        raise ValueError('Terminal audit saw a different number of native reward records')
    from run import writeout
    terminal.update(receipt_sha256=sha(out / 'receipt.json'), scenario=receipt['scenario'],
                    source_sha256=receipt['source_sha256'], steps=receipt['steps'])
    writeout(out / 'terminal.json', terminal)


if __name__ == '__main__':
    run_terminal()
