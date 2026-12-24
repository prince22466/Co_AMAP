"""Resumable short C8 native census/replay cases; never automate holdout."""
import argparse,fcntl,json,os,shutil,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from provenance import HERE,SMOKE_CASE,read_manifest,verify_lock,sha
from verify_short import verify_census,verify_replay

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--stock",type=Path,required=True)
    p.add_argument("--campaign4-data",type=Path,required=True)
    p.add_argument("--campaign5-data",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("train","holdout"),required=True)
    p.add_argument("--case-only",help="only the one predeclared development smoke")
    p.add_argument("--frozen-model",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if not 1<=a.workers<=4:raise ValueError("use 1..4 stock workers")
    if a.case_only and (a.case_only!=SMOKE_CASE or a.split!="train" or a.frozen_model):
        raise ValueError("one predeclared development smoke only")
    if a.split=="holdout" and (a.frozen_model is None or not a.frozen_model.is_file()):
        raise ValueError("freeze direct paired model before any blind census")
    if a.split=="train" and a.frozen_model:raise ValueError("development must not depend on test model")
    panel=a.out/a.split;panel.mkdir(parents=True,exist_ok=True)
    roots={"stock":a.stock.resolve(),"campaign4":a.campaign4_data.resolve(),"campaign5":a.campaign5_data.resolve()}
    all_rows=[r for r in read_manifest(a.manifest) if r["split"]==a.split]
    rows=[r for r in all_rows if not a.case_only or r["case"]==a.case_only]
    for r in rows:verify_lock(a.manifest,r,roots[r["dataset"]],a.repo.resolve())
    if not a.case_only and a.split=="train":
        smoke=panel/SMOKE_CASE
        r=next(r for r in rows if r["case"]==SMOKE_CASE)
        if not (smoke/"replay/receipt.json").is_file():raise ValueError("full development only after exact smoke verification")
        verify_replay(smoke/"replay",smoke/"census",r,a.manifest)
    with (panel/".running.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=dict(split=a.split,manifest_sha256=sha(a.manifest),source_hashes_sha256=sha(HERE/"source_hashes.json"),
                  frozen_model_sha256=sha(a.frozen_model) if a.frozen_model else None)
        phase=panel/"phase.json"
        if phase.exists() and json.loads(phase.read_text())!=meta:raise ValueError("frozen phase changed")
        phase.write_text(json.dumps(meta,indent=2)+"\n")
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
        def run(r):
            case=r["case"];base=panel/case;base.mkdir(exist_ok=True)
            census=base/"census";replay=base/"replay"
            for name,dest in (("census",census),("replay",replay)):
                complete=False
                if (dest/"receipt.json").is_file():
                    try:prior=json.loads((dest/"receipt.json").read_text())
                    except ValueError:prior={}
                    complete=bool(prior.get("source_hashes_sha256") and prior.get("native_trace_sha256"))
                if not complete:
                    if dest.exists():
                        dest.rename(base/f"{name}.partial-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}")
                    cache=panel/"cache"/case/name;cache.mkdir(parents=True,exist_ok=True)
                    local=dict(env,MPLCONFIGDIR=str(cache.resolve()),XDG_CACHE_HOME=str(cache.resolve()))
                    cmd=[sys.executable,str(HERE/"collect_short.py"),"--repo",str(a.repo.resolve()),"--data-root",str(roots[r["dataset"]]),
                         "--manifest",str(a.manifest.resolve()),"--phase",name,"--case",case,"--out",str(dest.resolve())]
                    if name=="replay":cmd.extend(["--census",str(census.resolve())])
                    log=base/f"{name}.{datetime.now().strftime('%Y%m%dT%H%M%S%f')}.log"
                    with log.open("w") as f:subprocess.run(cmd,env=local,stdout=f,stderr=subprocess.STDOUT,check=True)
                if name=="census":verify_census(census,r,a.manifest)
                else:verify_replay(replay,census,r,a.manifest)
                print("Verified",a.split,case,name,flush=True)
            return case
        stock=[r for r in rows if r["dataset"]=="stock"]
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            names=list(executor.map(run,stock))
        # Large generated geometry cases are processed alone after stock;
        # this is a memory constraint, not state/action sampling.
        for r in rows:
            if r["dataset"]!="stock":names.append(run(r))
        if a.case_only:
            print("Smoke verified only",names);return
        if a.frozen_model and sha(a.frozen_model)!=meta["frozen_model_sha256"]:raise ValueError("frozen model changed during blind captures")
        combined=a.out/f"{a.split}-combined"
        if combined.exists():
            combined=combined.with_name(combined.name+"-"+datetime.now().strftime("%Y%m%dT%H%M%S%f"))
        combined.mkdir()
        summary=dict(**meta,cases=[],paired_alternatives=0,pairs=0,states=0,sampled_states=0,empty_strata=0,
                     attempted_alternatives=0,duplicate_gateway=0,pristine_census_ticks=0,pristine_replay_ticks=0,matched_noop_ticks=0)
        with (combined/"pairs.jsonl").open("wb") as fd:
            for r in all_rows:
                base=panel/r["case"];c=verify_census(base/"census",r,a.manifest);rec,pairs=verify_replay(base/"replay",base/"census",r,a.manifest)
                info=dict(case=r["case"],layout=r["scenario"].split("/")[0],weather=r["scenario"].split("/")[1],
                    cohort=r["cohort"],source=r["source"],eligible_menus=c["eligible_menus"],eligible_ticks=c["eligible_ticks"],
                    paired_alternatives=len(pairs),pairs=len(pairs),states=len({v["state_id"] for v in pairs}),
                    sampled_states=len(rec["states"]),empty_strata=sum(v["status"]=="empty_stratum" for v in rec["strata"]),
                    attempted_alternatives=rec["selected"],duplicate_gateway=rec["emitted_noops"],
                    pristine_census_ticks=c["pristine_parent_action_checks"],pristine_replay_ticks=rec["pristine_parent_action_checks"],
                    matched_noop_ticks=sum(v["matched_noop_steps"] for v in rec["states"]),
                    census_receipt_sha256=sha(base/"census/receipt.json"),replay_receipt_sha256=sha(base/"replay/receipt.json"),
                    sample_plan_sha256=rec["sample_plan_sha256"])
                summary["cases"].append(info)
                for k,v in info.items():
                    if k in summary and isinstance(v,int):summary[k]+=v
                with (base/"replay/pairs.jsonl").open("rb") as f:shutil.copyfileobj(f,fd)
        summary["pairs_sha256"]=sha(combined/"pairs.jsonl")
        (combined/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        print(json.dumps({"combined":str(combined),"summary":summary},indent=2))
if __name__=="__main__":main()
