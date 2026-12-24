"""Resumable bounded C6 phase runner. No blind stage without a frozen model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from assemble_dense import assemble,verify_case
from collect_dense import HERE, read_manifest, sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--stock",type=Path,required=True)
    p.add_argument("--campaign4-data",type=Path,required=True)
    p.add_argument("--campaign5-data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--phase",choices=("train","holdout"),required=True)
    p.add_argument("--frozen-model",type=Path,help="required before launching any blind simulator cases")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if not 1<=a.workers<=6:raise ValueError("use 1..6 bounded workers")
    if a.phase=="holdout" and (a.frozen_model is None or not a.frozen_model.is_file()):
        raise ValueError("freeze the learned model and all acceptance rules before blind phase")
    roots={"stock":a.stock.resolve(),"campaign4":a.campaign4_data.resolve(),"campaign5":a.campaign5_data.resolve()}
    a.out.mkdir(parents=True,exist_ok=True)
    meta=dict(phase=a.phase, manifest_sha256=sha(a.manifest),
              frozen_model_sha256=sha(a.frozen_model) if a.frozen_model else None)
    if a.phase=="train" and a.frozen_model:raise ValueError("train stage must not depend on frozen test model")
    panel=a.out/a.phase
    panel.mkdir(exist_ok=True)
    with (panel/".running.lock").open("a") as lock:
        # Never duplicate an in-flight batch.
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lockpath=panel/"phase.json"
        if lockpath.exists() and json.loads(lockpath.read_text())!=meta:
            raise ValueError("cannot resume a differently frozen panel")
        lockpath.write_text(json.dumps(meta,indent=2)+"\n")
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
        def run(row):
            case=row["case"];dest=panel/case
            if (dest/"receipt.json").is_file():
                verify_case(row,dest,a.manifest,a.repo,roots)
                print("Verified existing",case,flush=True)
                return case
            if dest.exists():
                # Preserve interrupted raw partial output; never count incomplete arms.
                dest.rename(panel/f"{case}.partial-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}")
            cache=panel/"cache"/case;cache.mkdir(parents=True,exist_ok=True)
            local=dict(env,MPLCONFIGDIR=str(cache.resolve()),XDG_CACHE_HOME=str(cache.resolve()))
            log=panel/f"{case}.{datetime.now().strftime('%Y%m%dT%H%M%S%f')}.log"
            with log.open("w") as f:
                subprocess.run([sys.executable,str(HERE/"collect_dense.py"),"--repo",str(a.repo.resolve()),
                    "--data-root",str(roots[row["dataset"]]),"--manifest",str(a.manifest.resolve()),
                    "--case",case,"--out",str(dest.resolve())],env=local,stdout=f,stderr=subprocess.STDOUT,check=True)
            verify_case(row,dest,a.manifest,a.repo,roots)
            print("Verified completed",case,flush=True)
            return case
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            names=list(executor.map(run,[r for r in read_manifest(a.manifest) if r["split"]==a.phase]))
        if a.phase=="holdout" and sha(a.frozen_model)!=meta["frozen_model_sha256"]:
            raise ValueError("frozen model changed during blind collection")
        combined=a.out/f"{a.phase}-combined"
        if combined.exists():
            # Rebuild in a new directory, preserving old exact artifacts.
            combined=combined.with_name(combined.name+"-"+datetime.now().strftime("%Y%m%dT%H%M%S%f"))
        summary=assemble(panel,combined,a.manifest,a.phase,a.repo,roots)
        print(json.dumps({"completed":names,"combined":str(combined),"summary":summary},indent=2))
if __name__=="__main__":
    main()
