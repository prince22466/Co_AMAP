"""Bounded resumable C7 stages; no phase automatically starts the next."""
import argparse,fcntl,json,os,shutil,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from collect_window import HERE,read_manifest,read_plan,sha,AXES_SHA,source_record
from verify_window import verify

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--stock",type=Path,required=True)
    p.add_argument("--campaign4-data",type=Path,required=True)
    p.add_argument("--campaign5-data",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--axes",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--phase",choices=("census","gradient","line","blind"),required=True)
    p.add_argument("--policy",type=Path);p.add_argument("--census-root",type=Path)
    p.add_argument("--line-report",type=Path,help="required strict two-layout report for actual blind phase")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if not 1<=a.workers<=4:raise ValueError("use 1..4 bounded workers")
    if sha(a.axes)!=AXES_SHA:raise ValueError("axes freeze changed")
    rows=[r for r in read_manifest(a.manifest) if r["phase"]==("gradient" if a.phase=="census" else a.phase)]
    roots={"stock":a.stock.resolve(),"campaign4":a.campaign4_data.resolve(),"campaign5":a.campaign5_data.resolve()}
    for row in rows:source_record(row,roots[row["dataset"]],a.repo.resolve())
    if a.phase=="census" and (a.policy or a.census_root or a.line_report):raise ValueError("census reads no outcome policy")
    if a.phase!="census":
        if a.policy is None:raise ValueError("missing frozen policy set")
        pol=read_plan(a.policy,a.phase,a.axes,a.manifest)
        if a.phase=="gradient" and a.census_root is None:raise ValueError("gradient needs exact census prefix")
        if a.phase=="blind":
            if a.line_report is None:raise ValueError("blind requires strict accepted line report")
            line=json.loads(a.line_report.read_text())
            chosen=[v for v in line.get("arms",[]) if v["arm"]==line.get("arm")]
            if (line.get("beta") is None or len(chosen)!=1 or not chosen[0]["eligible"]
                or len(chosen[0]["values"])!=2 or not all(v["qualified"] for v in chosen[0]["values"])):
                raise ValueError("no two-layout strict line-stage acceptance; no blind")
            for arms in pol["cases"].values():
                actual=next(v for v in arms if any(v["theta"]))
                if actual["theta"]!=line["beta"] or actual["menu_radius"]!=line["menu_radius"]:
                    raise ValueError("blind coefficient differs from accepted frozen line report")
    panel=a.out/a.phase;panel.mkdir(parents=True,exist_ok=True)
    with (panel/".running.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=dict(phase=a.phase, manifest_sha256=sha(a.manifest),axes_sha256=sha(a.axes),
                  policy_set_sha256=sha(a.policy) if a.policy else None,
                  line_report_sha256=sha(a.line_report) if a.line_report else None)
        meta_path=panel/"phase.json"
        if meta_path.exists() and json.loads(meta_path.read_text())!=meta:raise ValueError("different frozen phase cannot resume")
        meta_path.write_text(json.dumps(meta,indent=2)+"\n")
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
        def run(row):
            case=row["case"];dest=panel/case
            completed=False
            if (dest/"receipt.json").exists():
                try:prior=json.loads((dest/"receipt.json").read_text())
                except ValueError:prior={}
                # Only a final augmented receipt, not the provisional inherited
                # native collector receipt, is eligible for exact reuse.
                completed=bool(prior.get("manifest_sha256") and prior.get("native_trace_sha256"))
            if completed:
                verify(dest,a.manifest,a.axes,a.phase,a.policy,a.census_root)
                print("Verified existing",a.phase,case,flush=True)
                return case
            if dest.exists():
                dest.rename(panel/f"{case}.partial-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}")
            cache=panel/"cache"/case;cache.mkdir(parents=True,exist_ok=True)
            local=dict(env,MPLCONFIGDIR=str(cache.resolve()),XDG_CACHE_HOME=str(cache.resolve()))
            log=panel/f"{case}.{datetime.now().strftime('%Y%m%dT%H%M%S%f')}.log"
            cmd=[sys.executable,str(HERE/"collect_window.py"),"--repo",str(a.repo.resolve()),"--data-root",str(roots[row["dataset"]]),
                 "--manifest",str(a.manifest.resolve()),"--phase",a.phase,"--case",case,"--axes",str(a.axes.resolve()),"--out",str(dest.resolve())]
            if a.policy:cmd.extend(["--policy",str(a.policy.resolve())])
            if a.census_root:cmd.extend(["--census-root",str(a.census_root.resolve())])
            with log.open("w") as f:subprocess.run(cmd,env=local,stdout=f,stderr=subprocess.STDOUT,check=True)
            verify(dest,a.manifest,a.axes,a.phase,a.policy,a.census_root)
            print("Verified completed",a.phase,case,flush=True)
            return case
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            names=list(executor.map(run,rows))
        if sha(a.axes)!=meta["axes_sha256"] or (a.policy and sha(a.policy)!=meta["policy_set_sha256"]):
            raise ValueError("freeze changed during phase")
        if a.phase=="census":
            target=panel/"all_menus.jsonl"
            tmp=panel/"all_menus.jsonl.partial"
            with tmp.open("wb") as fd:
                for row in rows:
                    with (panel/row["case"]/"menu_census.jsonl").open("rb") as source:shutil.copyfileobj(source,fd)
            os.replace(tmp,target)
            print("unlabelled combined census",str(target),"SHA",sha(target))
        summary=dict(**meta,cases=[dict(case=c,receipt_sha256=sha(panel/c/"receipt.json")) for c in names])
        (panel/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
