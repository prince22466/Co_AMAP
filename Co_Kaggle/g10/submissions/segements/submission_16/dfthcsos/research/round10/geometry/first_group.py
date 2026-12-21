"""Measure rank collapse in the matched first group candidate bank."""
import argparse
import json
from pathlib import Path
import numpy as np
from address_reseed import fit_block, make_candidate, nearest_builder, read_target

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("s14",type=Path)
p.add_argument("adapted",type=Path)
p.add_argument("out",type=Path)
a=p.parse_args()
t,pair,edges=read_target(a.s14)
n=pair.n
with np.load(a.adapted,allow_pickle=False) as dat:
    w,words,u=dat["w"],dat["words"],dat["u"]
    b,c=w.shape[1:]
    zg=w.transpose(0,2,1)@pair.feature(u)
    others=np.concatenate(zg[1:])
    residual=t-others.T@others
    def eval_candidate(diverse):
        bits=int(dat["bits"])
        project=nearest_builder(dat["templates"],bits,int(dat["mask"]))
        _,v,_,_=make_candidate(words[0],residual,pair,edges,bits,project,
                               n+np.arange(b),diverse,6,10,10479)
        f=pair.feature(v)
        sv=np.linalg.svd(f,compute_uv=False)
        return dict(exact_PSD_gain_ha2=fit_block(residual,f,c)[0],
                    unique_exact_physical_rows=len(np.unique(f.round(14),axis=0)),
                    pair_rank=int(np.count_nonzero(sv>2e-10*sv[0])))
    result={mode:eval_candidate(mode=="diverse") for mode in ("independent","diverse")}
a.out.write_text(json.dumps(result,indent=2)+"\n")
