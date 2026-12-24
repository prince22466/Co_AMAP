"""Run prespecified scenario cases as individual processes, then verify all receipts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from assemble import assemble, manifest, HERE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--manifest",type=Path,default=HERE/"panel.tsv")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--horizon",type=int,choices=(10,48),default=10)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
    for row in manifest(a.manifest):
        subprocess.run([sys.executable,str(HERE/"collect_panel.py"),"--repo",str(a.repo.resolve()),
                        "--manifest",str(a.manifest.resolve()),"--case",row["case"],
                        "--horizon",str(a.horizon),"--out",str(a.out/row["case"])],env=env,check=True)
    assemble(a.out,a.out/"combined",a.manifest,a.repo)


if __name__=="__main__":
    main()
