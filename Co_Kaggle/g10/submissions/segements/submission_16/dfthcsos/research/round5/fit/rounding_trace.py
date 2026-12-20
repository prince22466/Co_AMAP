"""Cross-round the R24 FeMoCo fit controls to isolate angle precision from fitting start."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target
from precision_compare import metrics
from orbital_pair_residual import CLASSES, energies


def evaluate(source, outputs):
    target,pair,edges=read_target(source)
    controls=[]
    for run in outputs:
        precision=int(run.name[1:])
        for arm in ("cross-only","lattice"):
            path=run / f"{arm}-continuous.npz"
            with np.load(path,allow_pickle=False) as data:
                u,w=data["U"],data["W"]
            before = {}
            for bits in (6,8,11):
                before[str(bits)],_=metrics(target,pair,edges,u,w,bits)
            fin=run/f"{arm}-requantized"/"diagnostic_seed.npz"
            with np.load(fin,allow_pickle=False) as d:
                x=np.einsum("rbc,rbk->rck",d["w"],pair.feature(d["u"]),optimize=True)
            x=x.reshape(-1,x.shape[-1])
            e=energies(pair,target-x.T@x,check=True)
            matched={"topology_classes":CLASSES,"squared_e2_by_class_ha2":e.tolist(),
                     "fraction_squared_e2":(e/e.sum()).tolist(),"decoded_e2_ha":float(np.sqrt(e.sum()))}
            controls.append({"fit_initial_word_bits":precision,"method":arm,
                             "continuous_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                             "rounding":before,"native_continued_topology":matched})
    return {"scope":"FeMoCo E2 diagnostics at matched R24/B25/C18. One coefficient pass per cross-rounding, no circuit or candidate.","controls":controls}

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("runs",nargs="+",type=Path)
    p=a.parse_args()
    with p.out.open("x",encoding="utf-8") as f:
        json.dump(evaluate(p.source,p.runs),f,indent=2,allow_nan=False); f.write("\n")
