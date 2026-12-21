"""Measure grouped-free signed coefficient relaxations on fixed FeMoCo words."""
import argparse,json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target
from union_floor import floor
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("diagnostics",type=Path,nargs="+");a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    ref=(pair.n,pair.i,pair.j,pair.d,t)
    ans={}
    for path in a.diagnostics:
        with np.load(path,allow_pickle=False) as dat:
            r,b,c=dat["w"].shape
            key=path.parent.name if path.name=="diagnostic.npz" else path.stem
            ans[key]=floor(dat["actual"],edges,int(dat["bits"]),r*min(b,c),ref)
        a.out.write_text(json.dumps(ans,indent=2)+"\n")
        print(key,ans[key],flush=True)
