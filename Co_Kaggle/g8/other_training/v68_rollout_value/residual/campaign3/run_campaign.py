"""Run predeclared common-state campaign with bounded independent workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from assemble_zones import assemble, manifest_with_freshness as manifest, HERE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if a.workers<1: raise ValueError("positive worker count required")
    planned=manifest(a.manifest)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
    def run(row):
        case=row["case"]
        # Every case gets separate writable caches, preventing concurrent initialization races.
        cache=a.out/"cache"/case
        cache.mkdir(parents=True)
        local=dict(env,MPLCONFIGDIR=str(cache.resolve()),XDG_CACHE_HOME=str(cache.resolve()))
        with (a.out/f"{case}.log").open("w") as log:
            result=subprocess.run([sys.executable,str(HERE/"collect_zones.py"),"--repo",str(a.repo.resolve()),
                       "--manifest",str(a.manifest.resolve()),"--case",case,"--out",str(a.out/case)],
                       env=local,stdout=log,stderr=subprocess.STDOUT)
        return {"case":case,"exit_code":result.returncode,
                "status":"completed" if result.returncode==0 else "failed: inspect case log"}
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        completed=list(executor.map(run,planned))
    (a.out/"execution_status.json").write_text(json.dumps(completed,indent=2)+"\n")
    if any(r["exit_code"] for r in completed):
        raise RuntimeError("One or more prespecified cases failed; no replacement or incomplete fit.")
    assemble(a.out,a.out/"combined",a.manifest,a.repo)


if __name__=="__main__":
    main()
