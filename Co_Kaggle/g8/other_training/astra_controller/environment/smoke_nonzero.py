"""One real simulator step with a scripted legal command; check nonzero cost logging.
Not an Astra decision or performance benchmark."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from smoke_replay import await_file, lines
from submit_command import publish

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--repo",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);run=out/"run"
    command=[sys.executable,str(Path(__file__).with_name("run.py").resolve()),"--repo",str(a.repo.resolve()),"--mode","bridge-test","--steps","1","--wall-minutes","2","--out",str(run)]
    with (out/"run.log").open("w") as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT);limit=time.monotonic()+120
        try:
            io=run/"agent_io";c=await_file(io/"contract.json",proc,limit);r=await_file(io/"readings"/"00000.json",proc,limit)
            # Strictly legal physical midpoints; exercise model-side validator.
            reply={x:r[x] for x in ("run_id","step","request_id")}
            reply.update(continuous_native=[(x["min_native_value"]+x["max_native_value"])/2 for x in c["actions"]["continuous"]],discrete=[1]*len(c["actions"]["discrete"]))
            publish(io,0,reply);proc.wait(timeout=max(1.,limit-time.monotonic()))
            if proc.returncode:raise RuntimeError(f"runner {proc.returncode}")
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=10)
    [row]=lines(run/"trace.jsonl");[cmd]=lines(run/"commands.jsonl");r=row["reward"];d=row["scoring_diagnostics"]
    assert cmd["submitted_normalized"]==row["gateway_action"]
    assert r["energy"]>0 and r["carbon"]>0
    assert abs(-r["reward"]-(r["comfort"]+r["energy"]+r["carbon"]))<1e-7
    assert abs(r["energy"]-.2*d["normalized_unweighted"]["energy"])<1e-7
    assert abs(r["carbon"]-.2*d["normalized_unweighted"]["carbon"])<1e-7
    assert abs(r["comfort"]-.6*d["normalized_unweighted"]["discomfort"])<1e-7
    zones=d["zones"];total=sum(x["average_occupancy"] for x in zones.values())
    shortfall=sum(x["average_occupancy"]*x["shortfall_at_5K_reference"] for x in zones.values())/total if total else 0
    assert abs(shortfall-d["normalized_unweighted"]["discomfort"])<1e-7
    report={"scope":"one-step scripted legal command, not Astra","energy_carbon_positive":True,"reward_matches_weighted_components":True,"room_shortfall_reconciled":True,"actual_weighted_loss":r,"raw_cost_USD":d["raw_cost_USD"],"raw_carbon_kg":d["raw_carbon_kg"],"total_average_occupancy":total}
    (out/"receipt.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
