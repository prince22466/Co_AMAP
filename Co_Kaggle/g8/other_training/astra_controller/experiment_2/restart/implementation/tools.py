"""Public-only live Astra tools, fixed outstanding request and append-only invocation log."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
IO = HERE / "agent_io"
LOG = HERE / "public_tool_calls.jsonl"


def pairs(items):
    output = {}
    for k, v in items:
        if k in output: raise ValueError(f"duplicate JSON key {k}")
        output[k] = v
    return output


def decode(raw):
    def invalid(x): raise ValueError(f"invalid JSON number {x}")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def load(path):
    return decode(Path(path).read_text())


def active():
    if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat("2026-12-28T23:39:00+00:00"):
        raise ValueError("authorized actor window ended")
    c = load(IO / "contract.json")
    i = load(IO / "history_index.json")
    if c.get("reward_feedback") is not False:
        raise ValueError("live tools require a loss-blind contract")
    step = i["completed_steps"]
    if i["run_id"] != c["run_id"] or type(step) is not int or not 0 <= step < c["planned_steps"]:
        raise ValueError("no outstanding request")
    r = load(IO / "readings" / f"{step:05d}.json")
    if r.get("run_id") != c["run_id"] or r.get("step") != step or r.get("history",{}).get("completed_steps") != step:
        raise ValueError("unreleased/foreign request")
    if "previous_reward_components" in r:
        raise ValueError("reward feedback forbidden")
    if (IO / "commands" / f"{step:05d}.json").exists():
        raise ValueError("command already published; wait for next reading")
    return r


def ensure_same(r):
    latest = active()
    for k in ("run_id", "step", "request_id"):
        if latest[k] != r[k]:
            raise ValueError("request changed during tool invocation")


def append_log(row):
    # fsync the public tool transcript; root separately snapshots off-VM.
    with LOG.open("a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step",type=int)
    p.add_argument("--run-id")
    p.add_argument("--request-id")
    sub = p.add_subparsers(dest="op", required=True)
    sub.add_parser("current")
    sub.add_parser("inspect")
    h=sub.add_parser("history")
    group=h.add_mutually_exclusive_group()
    group.add_argument("--last",type=int,default=None)
    group.add_argument("--steps",type=int,nargs="+")
    group.add_argument("--same-time",type=int)
    sub.add_parser("compile")
    c=sub.add_parser("compare")
    c.add_argument("--horizon",type=int,choices=range(1,13),default=6)
    c.add_argument("--history-steps",type=int,choices=range(1,2881),default=1440)
    c.add_argument("--detail",action="store_true")
    sub.add_parser("submit")
    a=p.parse_args()
    start=time.monotonic(); row={"at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"operation":a.op};result=None
    submitted=False
    try:
        r=active()
        ids={k:r[k] for k in ("run_id","step","request_id")};row.update(ids)
        if a.op=="current":
            result=r
        else:
            if (a.run_id,a.step,a.request_id)!=(r["run_id"],r["step"],r["request_id"]):
                raise ValueError("explicit current run/step/request IDs required")
            input_json=None
            if a.op in ("compile","compare","submit"):
                raw=sys.stdin.read(1000001)
                if len(raw)>1000000:raise ValueError("input too large")
                input_json=decode(raw)
                if type(input_json) is not dict or any(input_json.get(k)!=v for k,v in ids.items()) or type(input_json.get("step")) is not int:
                    raise ValueError("payload must echo exact current IDs")
                row["input"]=input_json
            if a.op=="history":
                args=["--last",str(a.last or 1)]
                if a.steps is not None:
                    if len(a.steps)>30 or any(x<0 or x>=r["step"] for x in a.steps):raise ValueError("only completed steps, max 30")
                    args=["--steps",*map(str,a.steps)]
                if a.last is not None and not 1<=a.last<=30:raise ValueError("last must be 1..30")
                if a.same_time is not None:
                    if not 1<=a.same_time<=10:raise ValueError("same-time days must be 1..10")
                    args=["--same-time",str(a.same_time)]
                cmd=[sys.executable,str(HERE/"tool_suit_1/history.py"),"--agent-io",str(IO),*args]
                row["arguments"]=args
            elif a.op=="submit":
                cmd=[sys.executable,str(HERE/"tool_suit_1/submit_command.py"),"--agent-io",str(IO),"--step",str(r["step"]),"--response","/dev/stdin"]
            else:
                cmd=[sys.executable,str(HERE/"tool_suit_2/cli.py"),"--agent-io",str(IO),a.op]
                if a.op in ("compile","compare"):cmd+=["--input","/dev/stdin"]
                if a.op=="compare":
                    args=["--history-steps",str(a.history_steps),"--horizon",str(a.horizon)]
                    if a.detail:args+=["--detail"]
                    cmd+=args;row["arguments"]=args
            ensure_same(r)
            proc=subprocess.run(cmd,input=json.dumps(input_json,allow_nan=False) if input_json is not None else "",text=True,capture_output=True,timeout=90,check=False)
            if proc.returncode:
                raise ValueError(proc.stderr.strip()[:1600] or f"tool returned {proc.returncode}")
            if a.op=="submit":
                submitted=True
                result={"accepted":True,**ids,"message":proc.stdout.strip()}
            else:
                result=decode(proc.stdout)
                ensure_same(r)
        # Public result and input are sufficient to audit tool usage. Never log hidden data.
        row.update(status="ok",output=result,elapsed_seconds=time.monotonic()-start)
        append_log(row)
        print(json.dumps(result,allow_nan=False))
    except Exception as e:
        row.update(status="error_after_publish" if submitted else "rejected",error=str(e),elapsed_seconds=time.monotonic()-start)
        append_log(row)
        print(json.dumps({"error":str(e),"published":submitted},allow_nan=False),file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    sys.exit(cli())
