"""Decompose exact packed FeMoCo Gram residual by orbital-pair topology."""
import argparse
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target


def class_masks(pair,p,q):
    """Distinguish the seven permutation classes, on one packed matrix row."""
    r,s=pair.i,pair.j
    d=(r==s)
    hits=(r==p)|(s==p)
    if p==q:
        return [d&hits,d&~hits,~d&hits,~d&~hits,np.zeros_like(d),
                np.zeros_like(d),np.zeros_like(d)]
    second=(r==q)|(s==q)
    empty=np.zeros_like(d)
    return [empty,empty,d&(hits|second),d&~(hits|second),
            hits&second,~d&(hits^second),~d&~(hits|second)]


CLASSES = ("ii|ii","ii|jj","ii|ij","ii|jk","ij|ij","ij|ik","ij|kl")


def energies(pair,mat,*,check=False):
    totals=np.zeros(len(CLASSES))
    for k,(p,q) in enumerate(zip(pair.i,pair.j,strict=True)):
        masks=class_masks(pair,p,q)
        if check:
            np.testing.assert_array_equal(np.sum(masks,axis=0),1)
        vals=np.square(mat[k])
        totals+=np.asarray([vals[m].sum() for m in masks])
    np.testing.assert_allclose(totals.sum(),np.square(mat).sum(),atol=1e-10,rtol=1e-10)
    return totals


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("fit",type=Path,nargs="+")
    a=parser.parse_args()
    t,pair,edges=read_target(a.source)
    result={"scope":"Chemical diagnostics by pair topology, no scoring assertions",
            "classes":CLASSES,"target_squares_ha2":energies(pair,t,check=True).tolist(),"fits":[]}
    for path in a.fit:
        with np.load(path,allow_pickle=False) as p:
            uc,wc=("U","W") if "U" in p else ("u","w")
            x=np.einsum("rbc,rbk->rck",p[wc],pair.feature(p[uc]),optimize=True)
        x=x.reshape(-1,x.shape[-1])
        sq=energies(pair,t-x.T@x)
        item={"checkpoint":path.parent.name if path.stem=="diagnostic_seed" else path.stem,
              "e2_ha":float(np.sqrt(sq.sum())),"squared_e2_by_class_ha2":sq.tolist(),
              "fraction_squared_e2":(sq/sq.sum()).tolist()}
        result["fits"].append(item)
        print(json.dumps(item),flush=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()

