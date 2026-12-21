"""Optimistic entry-budget lower bound for coordinate-subspace molecular atlases."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target

def entry_bound(t, caps, threshold):
    values=np.sort(np.square(t).ravel())[::-1].copy()
    tail=np.sqrt(np.r_[np.cumsum(values[::-1])[::-1],0.])
    needed=int(np.flatnonzero(tail<=threshold)[0])
    rows=[]
    for r,b,c in caps:
        cap=min(t.size,r*b*b)
        row=dict(R=r,B=b,C=c,ordered_entry_cap=cap,lower_E2_ha=float(tail[cap]))
        row["physical_sparsity"]={}
        for k in (2,3,4,5):
            support=min(t.shape[0],b*k*(k+1)//2)
            cap_k=min(t.size,r*support**2)
            row["physical_sparsity"][str(k)]=dict(ordered_entry_cap=cap_k,lower_E2_ha=float(tail[cap_k]))
        rows.append(row)
    return dict(packed_dim=t.shape[0],entry_count=t.size,gate_ha=threshold,
        min_arbitrary_entries_to_gate=needed,tail_before_gate_ha=float(tail[max(0,needed-1)]),
        tail_at_gate_ha=float(tail[needed]),
        minimum_canonical_total_rows_even_one_group=int(np.ceil(np.sqrt(needed))),rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    t,_,_=read_target(a.s14)
    caps=[(38,17,8),(32,19,10),(27,23,12),(22,27,14),(18,33,17),(14,43,22)]
    out=dict(s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),**entry_bound(t,caps,.020))
    a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
