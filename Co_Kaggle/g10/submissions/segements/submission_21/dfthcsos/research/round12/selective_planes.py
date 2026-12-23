"""Finite FeMoCo test: choose a raw angle precision transform per batch under the budget.

A transition cost depends on whether the previous and current raw batch changed.
The untouched pair reuses its exact Round 04 lane; all other transitions are
compiled, rather than charging them the cost of the new raw batch alone.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from codebook import sensitivity, compute_target, screen


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--verifier',required=True,type=Path)
    a.add_argument('--candidate',type=Path,required=True)
    a.add_argument('--fit-words',type=Path,required=True)
    a.add_argument('--anchor-cost',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--limit',type=int,default=2682)
    a.add_argument('--top',type=int,default=3)
    opt=a.parse_args()
    sys.path[:0]=[str(opt.verifier.resolve().parent),str((opt.candidate/'research/round01').resolve())]
    from dfthcsos.verify import load_inputs
    from compile_xor import build
    m=load_inputs(opt.candidate/'submission.npz')
    with np.load(opt.candidate/'submission.npz',allow_pickle=False) as f:
        orig=f['angle_words'].astype('uint8'); edges=f['tree_edges']
    with np.load(opt.fit_words,allow_pickle=False) as f:fitted=f['angle_words'].astype('uint8')
    W=sensitivity(orig,edges,m.w)
    orig=orig.reshape(1219,15,5).swapaxes(0,1)
    fitted=fitted.reshape(1219,15,5).swapaxes(0,1)
    refcost=[row['toffoli_like'] for row in json.loads(opt.anchor_cost.read_text())]
    modes=[orig,fitted]
    ones=2-2*np.cos(2*np.pi*(fitted.astype(int)-orig)/128)
    change=np.sum(W.reshape(1219,15,5).swapaxes(0,1)*ones,axis=(1,2))
    cost=np.zeros((15,2,2),dtype=int)
    width=np.zeros_like(cost)
    for k in range(15):
        for i in range(2):
            for j in range(2):
                if i==0 and j==0:
                    cost[k,0,0]=refcost[k];continue
                delta=modes[j][k] ^ (modes[i][k-1] if k else np.uint8(0))
                circ=build(delta,7,4)
                cost[k,i,j]=circ.operation_statistics().num_toffoli_like
                width[k,i,j]=circ.num_qubits
    masks=np.arange(1<<15)
    changed=(masks[:,None]>>np.arange(15))&1
    old=np.column_stack([np.zeros(len(changed),int),changed[:,:-1]])
    total=cost[np.arange(15),old,changed].sum(1)
    feasible=np.flatnonzero(total<=opt.limit)
    errs=changed@change
    top=feasible[np.argsort(errs[feasible],kind='stable')[:opt.top]]
    t,p,q,metric=compute_target(m)
    result=[]
    for mask in top:
        ch=changed[mask].astype(bool)
        new=orig.copy();new[ch]=fitted[ch]
        new=new.swapaxes(0,1).reshape(1219,75)
        result.append(dict(fitted_raw_lanes=list(map(int,np.flatnonzero(ch))),lookup_toffoli_per_pass=int(total[mask]),
                           surrogate=float(errs[mask]),**screen(new,m,edges,t,p,q,metric)))
    report=dict(budget=opt.limit,feasible_binary_masks=len(feasible),num_masks=len(masks),
                scope='all binary raw-batch choices screened by measured transition costs and angular surrogate; only top ranked tested with physical target; no full score',
                min_toffoli=int(total.min()),emitted_max_qubits=int(width.max()),cost_table=cost.tolist(),best=result)
    opt.out.write_text(json.dumps(report,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':main()
