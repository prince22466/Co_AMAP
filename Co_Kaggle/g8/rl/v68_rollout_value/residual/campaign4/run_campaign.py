"""Run predeclared common-state campaign with bounded independent workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from assemble_active import assemble, fresh_manifest as manifest, HERE
from prepare_data import generation_record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--data-root",type=Path,required=True,help="prepared isolated official Data overlay")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if a.workers<1: raise ValueError("positive worker count required")
    if generation_record(a.data_root.resolve())!=json.loads((HERE/"generation/generated_scenarios.json").read_text()):
        raise ValueError("prepared official generated scenario hashes differ")
    planned=manifest(a.manifest)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
    def run(row):
        case=row["case"]
        # Every case gets separate writable caches, preventing concurrent initialization races.
        cache=a.out/"cache"/case
        cache.mkdir(parents=True)
        local=dict(env,MPLCONFIGDIR=str(cache.resolve()),XDG_CACHE_HOME=str(cache.resolve()))
        with (a.out/f"{case}.log").open("w") as log:
            result=subprocess.run([sys.executable,str(HERE/"collect_active.py"),"--repo",str(a.repo.resolve()),"--data-root",str(a.data_root.resolve()),
                       "--manifest",str(a.manifest.resolve()),"--case",case,"--out",str(a.out/case)],
                       env=local,stdout=log,stderr=subprocess.STDOUT)
        return {"case":case,"exit_code":result.returncode,
                "status":"completed" if result.returncode==0 else "failed: inspect case log"}
    completed=[]
    # Complete development workers first even when larger procedural jobs
    # occupy the shared slots. Scheduling changes no state sample or RNG.
    for split in ("train","holdout"):
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            completed.extend(executor.map(run,[r for r in planned if r["split"]==split]))
        (a.out/"execution_status.json").write_text(json.dumps(completed,indent=2)+"\n")
        if any(r["exit_code"] for r in completed):
            raise RuntimeError("Prespecified phase failed; preserve receipts and do not replace cases.")
    if any(r["exit_code"] for r in completed):
        raise RuntimeError("One or more prespecified cases failed; no replacement or incomplete fit.")
    assemble(a.out,a.out/"combined",a.manifest,a.repo)


if __name__=="__main__":
    main()
