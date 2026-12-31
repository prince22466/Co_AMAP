"""Public causal chronological log. No evaluator state or hidden scoring fields."""
import argparse
import json
from pathlib import Path
from protocol import atomic_json, jsonable, native_observation, readable_clock


def history_pointer(completed_steps):
    return {"completed_steps":completed_steps,
            "latest_completed_step":completed_steps-1 if completed_steps else None,
            "index":"history_index.json", "directory":"history",
            "readings_directory":"readings"}


def init_history(io,run_id):
    io=Path(io)
    (io/"history").mkdir(exist_ok=False)
    atomic_json(io/"history_index.json",{"run_id":run_id,**history_pointer(0)})


def record_history(io,contract,request,reply,normalized_action,observation_after,native_action):
    """Write a completed public transition and then advance the atomic index.
    A command that merely arrived but was never applied does not become history.
    """
    io=Path(io);step=request["step"];run_id=contract["run_id"]
    index=json.loads((io/"history_index.json").read_text())
    if index["run_id"]!=run_id or index["completed_steps"]!=step or request["run_id"]!=run_id:
        raise ValueError("nonsequential history")
    path=io/"history"/f"{step:05d}.json"
    if path.exists():raise FileExistsError(path)
    atomic_json(path,{"run_id":run_id,"step":step,"request_id":request["request_id"],
        "clock_before":request["clock"],"reading_before":f"readings/{step:05d}.json",
        "applied_native":native_action,"applied_normalized":jsonable(normalized_action),
        "comment":reply.get("comment"),
        "next_readings_native":native_observation(observation_after,contract),
        "next_readings_normalized":jsonable(observation_after),
        "clock_after":readable_clock(observation_after,contract)})
    atomic_json(io/"history_index.json",{"run_id":run_id,**history_pointer(step+1)})


def load_history(io,steps):
    """Return only requested completed causal transitions, with original readings.
    The public index is the release boundary. Never return future files.
    """
    io=Path(io);idx=json.loads((io/"history_index.json").read_text())
    count=idx["completed_steps"];run_id=idx["run_id"]
    rows=[]
    for step in steps:
        if type(step) is not int or not 0<=step<count:raise ValueError(f"step {step} is not completed")
        name=f"{step:05d}.json"
        h=json.loads((io/"history"/name).read_text());r=json.loads((io/"readings"/name).read_text())
        if h["step"]!=step or r["step"]!=step or h["run_id"]!=run_id or r["run_id"]!=run_id:
            raise ValueError("history run/step mismatch")
        if h["request_id"]!=r["request_id"]:raise ValueError("history request mismatch")
        # Explicit public fields only, including when a research producer
        # adds extra fields to a packet. The evaluator's private trace is
        # separate and never returned here.
        reading_fields=("run_id","step","request_id","readings_native",
                        "readings_normalized","clock","previous_action","history")
        transition_fields=("run_id","step","request_id","clock_before","reading_before",
                           "applied_native","applied_normalized","comment",
                           "next_readings_native","next_readings_normalized","clock_after")
        rows.append({"reading_before":{k:r[k] for k in reading_fields if k in r},
                     "transition":{k:h[k] for k in transition_fields if k in h}})
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--agent-io",type=Path,required=True)
    group=p.add_mutually_exclusive_group();group.add_argument("--last",type=int,default=None)
    group.add_argument("--steps",type=int,nargs="+");group.add_argument("--same-time",type=int,metavar="DAYS")
    a=p.parse_args()
    idx=json.loads((a.agent_io/"history_index.json").read_text());count=idx["completed_steps"]
    if a.steps is not None:steps=a.steps
    elif a.same_time is not None:
        if a.same_time<1:p.error("--same-time DAYS must be positive")
        # At outstanding decision t=count, align by 288 simulated five-minute steps.
        steps=[count-288*i for i in range(1,a.same_time+1) if count-288*i>=0]
        steps.reverse()
    else:
        n=a.last if a.last is not None else 1
        if n<1:p.error("--last must be positive")
        steps=list(range(max(0,count-n),count))
    print(json.dumps({"completed_steps":count,"history":load_history(a.agent_io,steps)},allow_nan=False))
