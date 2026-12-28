"""Model-side command publisher: validate output before it can reach simulator."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from protocol import decode_reply


def strict_object(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError(f"duplicate JSON key {k}")
        result[k]=v
    return result


def publish(io, step, response):
    io=Path(io).resolve()
    name=f"{step:05d}.json"
    contract=json.loads((io/"contract.json").read_text())
    index=json.loads((io/"history_index.json").read_text())
    if (type(step) is not int or type(index["completed_steps"]) is not int
            or index["run_id"]!=contract["run_id"]
            or step!=index["completed_steps"]
            or not 0<=step<contract["planned_steps"]):
        raise ValueError("not the outstanding released request")
    request=json.loads((io/"readings"/name).read_text())
    if request["step"]!=step or request["run_id"]!=contract["run_id"]:
        raise ValueError("request does not match contract")
    decode_reply(response,contract,request["run_id"],step,request["request_id"])
    path=io/"commands"/name
    # Link a fully written file, atomically refusing duplicates/overwrite.
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf-8") as temp:
        tmp=Path(temp.name)
        try:
            json.dump(response,temp,allow_nan=False);temp.write("\n");temp.flush()
            os.link(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
    return path

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--agent-io",type=Path,required=True)
    p.add_argument("--step",type=int,required=True);p.add_argument("--response",type=Path,required=True)
    a=p.parse_args()
    if not 0<=a.step<8640:p.error("step outside 0..8639")
    try:
        result=publish(a.agent_io,a.step,json.loads(a.response.read_text(),object_pairs_hook=strict_object))
    except (ValueError,TypeError,OSError) as exc:
        p.exit(2,f"NOT SENT: {exc}\n")
    print(f"Accepted for step {a.step}: {result.name}")
