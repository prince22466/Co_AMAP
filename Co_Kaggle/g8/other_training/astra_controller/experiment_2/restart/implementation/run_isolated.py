"""One physical rollout: baseline V76 or causally connected Astra file bridge."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid
import numpy as np
from protocol import atomic_json, make_contract, native_observation, decode_reply, encode_action, jsonable, response_schema, readable_clock

from scoring_record import diagnostic_record
from history import init_history, record_history, history_pointer

V76_HASH = "d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f"

def wait_reply(path, timeout, deadline):
    start = time.monotonic()
    limit = min(start+timeout, deadline)
    while True:
        if time.monotonic() >= limit:
            raise TimeoutError("no response before deadline; no fallback action executed")
        if path.exists():
            def reject_duplicates(pairs):
                result = {}
                for key, value in pairs:
                    if key in result: raise ValueError(f"duplicate JSON key {key}")
                    result[key] = value
                return result
            reply = json.loads(path.read_text(), object_pairs_hook=reject_duplicates)
            if time.monotonic() >= limit: raise TimeoutError("late response")
            return reply, time.monotonic()-start
        time.sleep(0.01)  # only wait while response is absent; no fixed cadence

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--agent-io-dir", type=Path, required=True, help="separate model-facing directory")
    p.add_argument("--mode", choices=("baseline","astra","describe","bridge-test"), required=True)
    p.add_argument("--notebook", type=Path, help="exact tested V76, baseline only")
    p.add_argument("--case", default="building_train_4/atlanta_5")
    p.add_argument("--steps", type=int, default=8640)
    p.add_argument("--seed", type=int, default=184271)
    p.add_argument("--wall-minutes", type=float, required=True)
    p.add_argument("--response-timeout", type=float, default=120.)
    p.add_argument("--model-id", help="explicit model identification, required for astra mode")
    p.add_argument("--reasoning-effort", help="record requested inference effort")
    p.add_argument("--reward-feedback", action="store_true", help="research only; not competition-observation-only")
    a = p.parse_args()
    if not 1 <= a.steps <= 8640 or not np.isfinite(a.wall_minutes) or not a.wall_minutes > 0 or not np.isfinite(a.response_timeout) or a.response_timeout <= 0: p.error("invalid steps/budget")
    if a.mode == "astra" and not a.model_id: p.error("Astra mode requires explicit --model-id; use bridge-test for scripted integration")
    if a.mode == "astra" and a.reward_feedback:
        p.error("Astra mode must remain loss-blind; reward feedback is non-Astra research only")
    if a.mode == "bridge-test" and a.steps > 12: p.error("bridge-test limited to 12 steps")
    root, out = a.repo.resolve(), a.out.resolve()
    data = root/"Co_Kaggle/g8/competition_material/Data"
    cfg = (data/"smart_buildings/training_scenarios"/a.case/"config.gin").resolve()
    if not cfg.is_relative_to(data/"smart_buildings/training_scenarios") or not cfg.is_file(): p.error("unknown scenario")
    if a.mode == "baseline":
        if a.notebook is None: p.error("baseline requires --notebook")
        a.notebook = a.notebook.resolve()
        if hashlib.sha256(a.notebook.read_bytes()).hexdigest() != V76_HASH: p.error("not the exact optimized V76 notebook")
    out.mkdir(parents=True, exist_ok=False)
    io = a.agent_io_dir.resolve(); io.mkdir(exist_ok=False)
    (io/"readings").mkdir(); (io/"commands").mkdir()
    run_id = uuid.uuid4().hex
    start = time.monotonic()
    deadline = start + a.wall_minutes * 60
    env = None; completed = 0; totals = np.zeros(3); peak = 0.; latencies = []
    status = "failed"; error = None
    sys.path[:0] = [str(data), str(root)]
    os.chdir(data)
    try:
        from Co_Kaggle.g8.rl.common.simulator import load_controller, validate_action, weighted_losses
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
        from smart_buildings.smart_control.environment.environment import is_discrete_setpoint
        random.seed(a.seed); np.random.seed(a.seed)
        env = load_hybrid_environment(cfg)
        # Match organizer evaluate.py and previously measured V76 runtime profile.
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.
        meta = create_building_meta_data(env, cfg.parent)
        spec = env.action_spec()
        policy = load_controller(76, path=a.notebook)(meta,spec) if a.mode == "baseline" else None
        contract = make_contract(meta, env._device_action_tuples, env._id_map.inv, is_discrete_setpoint, env.occupancy_normalization_constant)
        # Preserve raw public geometry in a separate lossless artifact so the model need not
        # consume millions of JSON characters on every request.
        geometry={k:np.asarray(meta[k]) for k in ("floor_plan","zone_map") if meta.get(k) is not None}
        if geometry:
            np.savez_compressed(io/"geometry.npz",**geometry)
            contract["geometry"]={"file":"geometry.npz","arrays":{k:{"shape":list(v.shape),"dtype":str(v.dtype)} for k,v in geometry.items()}}
        contract.update(run_id=run_id, planned_steps=a.steps, reward_feedback=a.reward_feedback, history_format=1)
        init_history(io,run_id)
        atomic_json(io/"contract.json", contract)
        atomic_json(io/"response_schema.json", response_schema(contract))
        obs,_ = env.reset()
        prev_action = prev_result = None
        if a.mode=="describe":
            atomic_json(io/"readings"/"00000.json",{"run_id":run_id,"step":0,"request_id":uuid.uuid4().hex,
                "readings_native":native_observation(obs,contract),"readings_normalized":jsonable(obs),"clock":readable_clock(obs,contract),"previous_action":None,"history":history_pointer(0)})
            status="described"
            return
        with (out/"trace.jsonl").open("x", encoding="utf-8", buffering=1) as trace, (out/"commands.jsonl").open("x", encoding="utf-8", buffering=1) as commands:
            for step in range(a.steps):
                if time.monotonic() >= deadline: raise TimeoutError("run wall budget exhausted")
                request_id=uuid.uuid4().hex
                packet = {"run_id":run_id, "step":step, "request_id":request_id, "readings_native":native_observation(obs,contract), "readings_normalized":jsonable(obs), "clock":readable_clock(obs,contract),
                          "previous_action":prev_action,"history":history_pointer(step)}
                if a.reward_feedback: packet["previous_reward_components"] = prev_result
                name = f"{step:05d}.json"
                response_path=io/"commands"/name
                if response_path.exists(): raise ValueError("premature command file before request")
                atomic_json(io/"readings"/name, packet)
                t = time.monotonic()
                if policy is not None:
                    action = validate_action(policy.get_action(obs), spec)
                    reply = {"run_id":run_id, "step":step,"request_id":request_id, **encode_action(action, contract)}
                else:
                    reply,_ = wait_reply(response_path,a.response_timeout,deadline)
                    action = validate_action(decode_reply(reply,contract,run_id,step,request_id), spec)
                latency = time.monotonic()-t
                latencies.append(latency)
                if time.monotonic() >= deadline: raise TimeoutError("wall budget exhausted before applying command")
                # Persist command BEFORE dispatch, so a failed step cannot erase it.
                command_record = {"step":step,"proposed":reply,"submitted_normalized":jsonable(action),
                                  "submitted_native":encode_action(action,contract),"latency_seconds":latency}
                commands.write(json.dumps(command_record,allow_nan=False)+"\n")
                obs,reward,done,trunc,_=env.step(action)
                info,r=env.get_reward_info_and_response()
                parts=weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
                vals=[float(parts[k]) for k in ("energy","carbon","comfort")]
                if not all(np.isfinite(vals)) or not np.isfinite(reward): raise ArithmeticError("nonfinite reward")
                if not np.isclose(-float(reward),sum(vals),rtol=1e-5,atol=1e-7): raise ArithmeticError("actual reward and weighted costs differ")
                totals += vals
                for room in info.zone_reward_infos.values():
                    if room.average_occupancy > 0:
                        peak=max(peak,room.heating_setpoint_temperature-room.zone_air_temperature,
                                 room.zone_air_temperature-room.cooling_setpoint_temperature)
                prev_result={"reward":float(reward),**parts}
                prev_action=encode_action(action,contract)
                trace.write(json.dumps(jsonable({"step":step,"request":packet,"proposed":reply,
                    "executed":prev_action,"gateway_action":jsonable(action),"reward":prev_result,"scoring_diagnostics":diagnostic_record(info,r),"latency_seconds": latency,
                    "next_readings_normalized":jsonable(obs),"simulated_timestamp_after":str(env.current_simulation_timestamp)}),allow_nan=False)+"\n")
                # Commit only after validated dispatch and successful evaluation. The public
                # history contains no reward, hidden room occupancy or simulator timestamps.
                record_history(io,contract,packet,reply,action,obs,prev_action)
                completed += 1
                if completed % 12 == 0:
                    atomic_json(out/"progress.json",{"completed":completed,"mean_loss":float(totals.sum()/completed)})
                if (done or trunc) and completed < a.steps: raise RuntimeError("environment ended early")
        status="complete"
    except Exception as exc:
        error=type(exc).__name__+": "+str(exc)
        raise
    finally:
        try:
            if env is not None: env.close()
        finally:
            atomic_json(out/"summary.json",jsonable({"status":status,"error":error,"mode":a.mode,"run_id":run_id,
               "case":a.case,"seed":a.seed,"target_steps":a.steps,"completed_steps":completed,
               "reward_feedback":a.reward_feedback,"occupancy_normalization":getattr(env,"occupancy_normalization_constant",None),
               "full_episode_comparison_eligible":status=="complete" and completed==8640 and not a.reward_feedback and a.mode in ("astra","baseline"),
               "model_id_reported":a.model_id,"reasoning_effort_requested":a.reasoning_effort,
               "mean_weighted_energy_carbon_discomfort":(totals/completed).tolist() if completed else None,
               "mean_loss":float(totals.sum()/completed) if completed else None,"max_occupied_excursion_K":float(peak),
               "decision_latency_s_percentiles":{str(q):float(np.percentile(latencies,q)) for q in (50,95,99,100)} if latencies else {},
               "elapsed_seconds":time.monotonic()-start,"baseline_notebook_sha256":V76_HASH if a.mode=="baseline" else None,
               "fallback_actions":0}))
if __name__=="__main__":main()
