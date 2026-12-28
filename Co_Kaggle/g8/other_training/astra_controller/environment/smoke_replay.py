"""Engineering verification only: 3-step exact V76 command replay via IPC.
This is NOT Astra inference or a research benchmark. No full episode.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from protocol import atomic_json
from history import load_history

HERE=Path(__file__).resolve().parent

def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def await_file(path, child, deadline):
    while not path.exists():
        if child.poll() is not None: raise RuntimeError(f"runner ended: {child.returncode}")
        if time.monotonic() >= deadline: raise TimeoutError("smoke deadline")
        time.sleep(.01)
    return json.loads(path.read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--notebook",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    before,after=out/"v76",out/"bridge"
    command=[sys.executable,str(HERE/"run.py"),"--repo",str(a.repo.resolve()),"--steps","3","--wall-minutes","2"]
    with (out/"baseline.log").open("w") as log:
        subprocess.run(command+["--mode","baseline","--notebook",str(a.notebook.resolve()),"--out",str(before)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=125)
    baseline=lines(before/"trace.jsonl")
    if len(baseline)!=3: raise RuntimeError("baseline didn't complete 3 steps")
    with (out/"bridge.log").open("w") as log:
        child=subprocess.Popen(command+["--mode","bridge-test","--out",str(after)],stdout=log,stderr=subprocess.STDOUT)
        try:
            limit=time.monotonic()+120
            io=after/"agent_io"
            c=await_file(io/"contract.json",child,limit)
            schema=await_file(io/"response_schema.json",child,limit)
            assert schema["properties"]["continuous_native"]["minItems"]==len(c["actions"]["continuous"])
            assert schema["properties"]["discrete"]["minItems"]==len(c["actions"]["discrete"])
            for i,row in enumerate(baseline):
                name=f"{i:05d}.json"
                reading=await_file(io/"readings"/name,child,limit)
                assert reading["readings_normalized"]==row["request"]["readings_normalized"]
                assert "previous_reward_components" not in reading
                assert len(c["actions"]["continuous"])==len(row["executed"]["continuous_native"])
                assert len(c["actions"]["discrete"])==len(row["executed"]["discrete"])
                response={k:reading[k] for k in ("run_id","step","request_id")}
                atomic_json(io/"commands"/name,{**response,**row["executed"],"comment":f"Scripted replay verification, step {i}; not a model decision."})
            child.wait(timeout=max(1.,limit-time.monotonic()))
            if child.returncode:raise RuntimeError(f"bridge exited {child.returncode}")
        finally:
            if child.poll() is None:child.terminate();child.wait(timeout=10)
    actual=lines(after/"trace.jsonl");commands=lines(after/"commands.jsonl")
    assert len(actual)==len(commands)==3
    history=load_history(after/"agent_io",range(3))
    assert len(history)==3
    for i,(expected,row,sent) in enumerate(zip(baseline,actual,commands)):
        np.testing.assert_array_equal(expected["gateway_action"]["continuous_action"],row["gateway_action"]["continuous_action"])
        np.testing.assert_array_equal(expected["gateway_action"]["discrete_action"],row["gateway_action"]["discrete_action"])
        assert expected["next_readings_normalized"]==row["next_readings_normalized"]
        assert expected["reward"]==row["reward"]
        assert expected["scoring_diagnostics"]==row["scoring_diagnostics"]
        assert "scoring_diagnostics" not in row["request"]
        assert len(row["scoring_diagnostics"]["zones"])==54
        assert sent["submitted_normalized"]==row["gateway_action"]
        assert sent["step"]==row["step"]==i
        logged=history[i]["transition"]
        assert logged["applied_normalized"]==row["gateway_action"]
        assert logged["next_readings_normalized"]==row["next_readings_normalized"]
        assert logged["comment"]==sent["proposed"]["comment"]
        assert history[i]["reading_before"]["readings_normalized"]==row["request"]["readings_normalized"]
        assert "scoring_diagnostics" not in logged and "reward" not in logged
    b=json.loads((before/"summary.json").read_text());v=json.loads((after/"summary.json").read_text())
    assert b["completed_steps"]==v["completed_steps"]==3
    assert b["mean_weighted_energy_carbon_discomfort"]==v["mean_weighted_energy_carbon_discomfort"]
    assert v["mode"]=="bridge-test" and not v["full_episode_comparison_eligible"]
    receipt={"scope":"three physical steps, V76 scripted command replay, no Astra model",
             "exact_pairs":3,"observations":len(c["observations"]),"continuous":len(c["actions"]["continuous"]),
             "discrete":len(c["actions"]["discrete"]),"equal_actions_readings_rewards":True,
             "logged_commands":len(commands),"logged_public_transitions":len(history),"comments_preserved":True,"fallback_actions":v["fallback_actions"],
             "baseline_status":b["status"],"bridge_status":v["status"]}
    atomic_json(out/"receipt.json",receipt);print(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
