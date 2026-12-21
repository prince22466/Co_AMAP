"""Conservative fixed-dictionary FeMoCo floors after removing all grouping."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import qr,eigvalsh
from compact_lookup_frontier import case
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from frozen_dictionary import target
from window_templates import project, metrics_reader

def floor(words,edges,bits,rank,reference):
    n,i,j,s,t=reference
    u=reconstruct_u_vectors(words[n:]/(1<<(bits-1)),edges)
    A=(u[:,i]*u[:,j]*s).T
    # Retain all QR columns (even null directions) to avoid overstating a
    # floor for a rounded or rank-deficient dictionary.
    Q,_=qr(A,mode="economic",check_finite=False)
    m=Q.T@(t@Q); m=(m+m.T)*.5
    norm=float(np.vdot(t,t))
    eig=eigvalsh(m,check_finite=False)
    pos=np.maximum(eig[::-1][:rank],0.)
    return dict(union_floor_ha=float(np.sqrt(max(0.,norm-np.vdot(m,m)))),
                union_psd_ranked_floor_ha=float(np.sqrt(max(0.,norm-pos@pos))),
                relaxed_pair_dimension=Q.shape[1],orthogonality_error=float(np.linalg.norm(Q.T@Q-np.eye(Q.shape[1]))))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("paths",type=Path,nargs="+")
    a=p.parse_args()
    ref=target(a.g10,a.g10/"competition_material/google-verifiable-quantum-circuit-compilation/dfthcsos/FeMoCo76o113e.fcidump")
    out=[]
    for path in a.paths:
        shape,bits,_,g,_,_=case(path)
        _,edges=metrics_reader(path)
        tab=project(g,bits,range(bits-1),3)
        table=[("native",None,g)]+[("all",k,tab[k]) for k in (1,2,3)]
        rows=[]
        for arm,k,w in table:
            row=dict(arm=arm,k=k,**floor(w,edges,bits,shape[0]*min(shape[1:]),ref))
            print(json.dumps({"bits":bits,**row}),flush=True);rows.append(row)
        out.append(dict(bits=bits,path=path.name,shape=list(shape),rows=rows))
        a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
