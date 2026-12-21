"""Count the emitted paired-page lookup before building or testing KMBs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import heuristic_costs
from paired_pages import CAP
from compact_qrom import bit_table
from prefix_dfs import anf_coefficients, output_basis

def rank(A):
    packed=np.packbits(np.ascontiguousarray(A),axis=1,bitorder="little")
    base={}
    for wire in packed:
        v=int.from_bytes(wire.tobytes(),"little")
        while v:
            p=v.bit_length()
            if p not in base:
                base[p]=v
                break
            v^=base[p]
    return len(base)

def price(raw,l,k):
    a,d=raw.shape
    n=(a-1).bit_length()
    if not 1<=l<n-1 or not 1<=k<n-l-1:return None
    h=n-l-1;m=h-k;L=1<<l;M=1<<m
    work=max(M-1,h)
    width=n+d+(L-1-l)+work+k+2
    if width>128:return None
    split=1<<(n-1)
    lo,_=output_basis(raw[:split])
    f=anf_coefficients(lo).reshape(1<<h,L,d)
    lower=(L-1-l)+((1<<k)-1)+(1<<k)*(M-1)
    for p in range(1<<k):
        for j in range(d):
            lower+=(rank(f[p*M:(p+1)*M,1:,j])+1)//2
    x=raw[split:]
    pages={}
    for i in range((len(x)+L-1)//L):
        padded=np.zeros((L,d),bool)
        live=x[i*L:(i+1)*L]
        padded[:len(live)]=live
        if padded.any():pages[i]=padded
    def keys(pp):
        return {(j,p>>(h-j)) for j in range(1,h+1) for p in pp}
    parts=[]; cur=[]
    for p in pages:
        if len(keys(cur+[p]))>work:
            parts.append(cur)
            cur=[]
        cur.append(p)
    if cur:parts.append(cur)
    upper=0
    for pp in parts:
        upper+=len(keys(pp))
        merged,_=output_basis(np.concatenate([pages[p] for p in pp]))
        ff=np.stack([anf_coefficients(row) for row in merged.reshape(len(pp),L,d)])
        upper+=sum((rank(ff[:,1:,j])+1)//2 for j in range(d))
    return lower+upper,width

def plans(d, lookup_cases, verify=None):
    tab=d["actual"]; b=int(d["bits"]); shape=d["w"].shape;n=(len(tab)-1).bit_length()
    hh=heuristic_costs(76,*shape,b)
    out=[]
    for j in lookup_cases:
        raws=[bit_table(x,b) for x in batch_deltas(tab,j)]
        for l in (5,6):
            for k in range(1,n-l-1):
                bs=[price(a,l,k) for a in raws]
                if not bs or bs[0] is None:continue
                t=sum(z[0] for z in bs)
                q=max(z[1] for z in bs)
                scoreq=hh["persistent_qubits"]+j*b+max(hh["temporary_qubits"],q-n-j*b)
                cost=(hh["toffoli"]+2*t)*scoreq
                out.append(dict(J=j,L=l,K=k,angle_T_pass=t,peak_Q=q,scored_Q=scoreq,
                                cost_TQ=cost,lambda_cap=CAP/cost))
                if verify is not None and (j,l,k)==tuple(verify[key] for key in ("J","L","K")):
                    assert [(u,v) for u,v in bs]==[tuple(x) for x in verify["batches"]],(bs,verify["batches"])
    return sorted(out,key=lambda x:x["cost_TQ"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--J",nargs="+",type=int,default=[3,4,5,6,7])
    p.add_argument("--verify",type=Path)
    a=p.parse_args()
    digest=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    d=dict(np.load(a.archive,allow_pickle=False))
    ref=json.loads(a.verify.read_text()) if a.verify else None
    if ref:assert ref["archive_sha256"]==digest and ref["J"] in a.J
    out=dict(archive_sha256=digest,shape=list(d["w"].shape),plans=plans(d,a.J,ref))
    a.out.write_text(json.dumps(out,indent=2)+"\n")
    print(out["plans"][:5],flush=True)

if __name__=="__main__":
    main()
