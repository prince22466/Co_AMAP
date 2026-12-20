"""Fixed FeMoCo projection decomposition; no circuit cost."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target

def measure(t,pair,path):
    with np.load(path,allow_pickle=False) as x:
        u,w=x["u"],x["w"]
    f=pair.feature(u)
    flat=f.reshape(-1,f.shape[-1])
    q,s,_=np.linalg.svd(flat.T,full_matrices=False)
    q=q[:,s>s[0]*1.e-9]
    local=q.T@t@q
    pos=np.maximum(np.linalg.eigvalsh(local),0)
    floor=float(np.sqrt(max(0,np.square(t).sum()-np.square(pos).sum())))
    channels=(w.swapaxes(-1,-2)@f).reshape(-1,f.shape[-1])
    error=float(np.linalg.norm(t-channels.T@channels))
    _,sv,orth=np.linalg.svd(f,full_matrices=False)
    orth[sv<sv[:,:1]*1.e-9]=0
    gram=orth.reshape(-1,f.shape[-1])@orth.reshape(-1,f.shape[-1]).T
    r,b,_=orth.shape
    off=np.square(gram.reshape(r,b,r,b)).sum(axis=(1,3))
    off[np.diag_indices(r)]=0
    return {"arm":path.stem,"e2_ha":error,"union_span_rank":q.shape[1],"all_groups_forgotten_psd_lower_bound_ha":floor,
        "max_pair_overlap_squared_frob":float(off.max()),"mean_pair_overlap_squared_frob":float(off.sum()/(r*(r-1))),
        "digest_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("artifacts",type=Path,nargs="+")
    p=a.parse_args()
    t,pair,edges=read_target(p.source)
    result=[measure(t,pair,x) for x in p.artifacts]
    p.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    main()
