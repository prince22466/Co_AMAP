"""OFFLINE ONLY: public-observation forecast audit, never run in live controller.

Replay forecasts from a frozen decision-time view then compare to subsequently
released PUBLIC observations. The committed historical action is supplied as
the candidate under evaluation, not used as a training input. No scorer logs.
"""
import argparse,json,time
import numpy as np
from public_tools import PublicArchive
from physics import Building
from adaptive import Adaptive
from cli import clean


def evaluate(path,steps,history_steps):
    results=[]
    for step in steps:
        started=time.monotonic()
        before=PublicArchive(path,step)
        b=Building(before)
        lag=b.params["room_sensor_delay_steps"]
        # The evaluator is a separate later-released public view. Only the
        # historical candidate action crosses into prediction; later observations
        # are read below, outside the decision-time model.
        after=PublicArchive(path,step+lag+1)
        committed=after.transition(step)["applied_native"]
        model=Adaptive(b,before.packets(history_steps))
        forecast=model.candidate(committed,1)
        pred=forecast["trajectory"][0]
        target=b.unpack(after.current)["temp"]
        actual_flow=b.unpack(after.read(step+1))["q"]
        center=np.array([pred["rooms"][r]["center_K"] for r in b.rooms])
        lower=np.array([pred["rooms"][r]["lower_K"] for r in b.rooms])
        upper=np.array([pred["rooms"][r]["upper_K"] for r in b.rooms])
        support=np.array([pred["rooms"][r]["historical_feature_support"] for r in b.rooms])
        persistence=b.unpack(before.current)["temp"]
        q_pred=np.array([forecast["ahus_projected_flow_m3_s"][a] for a in b.ahus])
        valid=np.isfinite(target)&np.isfinite(center)&np.isfinite(lower)&np.isfinite(upper)&np.isfinite(persistence)
        errs=np.abs(center-target); naive=np.abs(persistence-target)
        def mean(v):return float(np.mean(v)) if len(v) else None
        row={"step":step,"clock":before.current["clock"],"max_fit_step":model.states[-1]["step"],
             "label_public_reading_step":after.step,"rooms_with_forecast":int(np.sum(valid)),
             "rooms_with_calibrated_feature_support":int(np.sum(valid&support)),
             "rooms":len(valid),"temperature_mae_K":mean(errs[valid]),"persistence_mae_K":mean(naive[valid]),
             "heuristic_interval_coverage":mean((lower[valid]<=target[valid])&(upper[valid]>=target[valid])),
             "supported_mae_K":mean(errs[valid&support]),"supported_persistence_mae_K":mean(naive[valid&support]),
             "flow_mae_m3_s":mean(np.abs(q_pred-actual_flow)[np.isfinite(q_pred)&np.isfinite(actual_flow)]),
             "elapsed_seconds":time.monotonic()-started}
        results.append(row)
    return {"offline_only":True,"note":"Sampled archived decisions, not independent episodes or prospective action-performance tests.",
            "audit":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent-io",required=True)
    p.add_argument("--steps",type=int,nargs="+",required=True)
    p.add_argument("--history-steps",type=int,default=1440)
    a=p.parse_args()
    print(json.dumps(clean(evaluate(a.agent_io,a.steps,a.history_steps)),allow_nan=False,indent=2))
