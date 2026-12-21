"""Necessary replacement budgets for one fixed molecular-chemistry incumbent."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh, qr
from quantized_pursuit import read_target
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

def signed_frontier(res, caps, gate):
    ev = eigvalsh(res, check_finite=False)
    pos = ev[ev > 0][::-1]
    neg = -ev[ev < 0]
    def tail(k):
        return float(np.sqrt(np.dot(pos[k:],pos[k:])+np.dot(neg[k:],neg[k:])))
    need = next(k for k in range(len(ev)+1) if tail(k) <= gate)
    return dict(positive_directions=int(len(pos)), negative_directions=int(len(neg)),
                min_rank_per_sign=need, before_gate_ha=tail(max(0,need-1)),
                at_gate_ha=tail(need),
                budgets={str(c):{str(k):tail(k*c) for k in (0,1,2,4,8,12,16,20,24,27)} for c in caps})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('out',type=Path)
    p.add_argument('archives',type=Path,nargs='+')
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    out={}
    for path in a.archives:
        with np.load(path,allow_pickle=False) as d:
            r,b,c=d['w'].shape
            u=reconstruct_u_vectors(d['actual'][pair.n:]/(1<<(int(d['bits'])-1)),edges)
            f=pair.feature(u).reshape(r,b,-1)
            x=(d['w'].transpose(0,2,1)@f).reshape(r*c,-1)
        res=t-x.T@x
        q=qr(f.reshape(r*b,-1).T,mode='economic',check_finite=False)[0]
        block=q.T@t@q
        off=t-q@(q.T@t)
        s2=np.maximum(eigvalsh(off@off.T,check_finite=False),0)[::-1]
        tails=np.sqrt(np.r_[np.cumsum(s2[::-1])[::-1],0])
        j=int(np.flatnonzero(tails<=0.020)[0])
        out[path.stem]=dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            shape=[r,b,c], exact_e2_ha=float(np.linalg.norm(res)),
            fixed_union_floor_ha=float(np.sqrt(max(0.,np.vdot(t,t)-np.vdot(block,block)))),
            min_new_directions_any_old_weights=j, append_before_gate_ha=float(tails[max(0,j-1)]),
            append_at_gate_ha=float(tails[j]), fixed_untouched_groups=signed_frontier(res,[c],.020))
        print(path.name,out[path.stem],flush=True)
    a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
