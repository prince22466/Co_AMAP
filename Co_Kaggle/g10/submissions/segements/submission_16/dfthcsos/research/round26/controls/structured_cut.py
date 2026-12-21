"""A local PSD-cone shadow witness for the fixed FeMoCo group charts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm
from quantized_pursuit import read_target


def positive_cut(target, res, qgroup, params, upper_order):
    # All operations happen in the union span. Each local correction is
    # globally PSD. Once a local dual block becomes negative semidefinite,
    # later corrections cannot invalidate it.
    L=len(qgroup)
    gram=[[q.T@v for v in qgroup] for q in qgroup]
    block=[q.T@res@q for q in qgroup]
    local_target=[q.T@target@q for q in qgroup]
    mass=[]
    already=set()
    slack=params['slack']
    initial=[float(eigh(x,subset_by_index=(len(x)-1,len(x)-1),eigvals_only=True,
                         check_finite=False)[0]) for x in block]
    for _ in range(L):
        remaining=[k for k in range(L) if k not in already]
        e=[];b=[]
        for k in remaining:
            a,v=eigh(.5*(block[k]+block[k].T),check_finite=False)
            # Objective weights the cost in exact H (PSD up to the benign
            # reference rounding tails); this is only an ordering heuristic.
            kappa=float(np.sum(a.clip(0.)*np.diag(v.T@local_target[k]@v)))
            e.append((a,v)); b.append((float(a[-1]),-kappa,k))
        if upper_order:
            at=max(range(len(remaining)),key=lambda i:b[i])
        else:
            at=max(range(len(remaining)),key=lambda i:b[i][1])
        g=remaining[at]; already.add(g)
        vals,u=e[at];sg=vals>0.
        if not np.any(sg):
            continue
        v0=u[:,sg]*np.sqrt(vals[sg])
        mass.append(qgroup[g]@v0)
        for i in range(L):
            v=gram[i][g]@v0
            block[i]-=v@v.T
    Q=np.column_stack(mass)
    w=res-Q@Q.T
    gaps=[eigh(q.T@(w@q),eigvals_only=True,check_finite=False,
                 subset_by_index=(q.shape[1]-1,q.shape[1]-1))[0] for q in qgroup]
    eps=max(0.,max(gaps))+slack
    base_norm2=params['far_norm2']
    dot0=params["far_norm2"]+np.vdot(w,target)-eps*np.trace(target)-slack
    y=w-eps*np.eye(len(w))
    d=float(np.sqrt(base_norm2+np.vdot(y,y))+slack)
    return dict(order_rule="largest_local_leak" if upper_order else "lowest_local_target_cost",
                span_columns=len(w),cut_columns=Q.shape[1],residual_dual_before_slack=max(gaps),
                maximum_initial_positive_leak_Ha=max(initial),bound_Ha=max(0.,float(dot0/d)),
                protected_dot_Ha2=float(dot0),adjusted_norm_Ha=d)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    t,pair,_=read_target(a.s14)
    d=np.load(a.archive,allow_pickle=False);u,w=d["u"],d["w"]
    f=pair.feature(u);nd=len(t);x=(w.transpose(0,2,1)@f).reshape(-1,nd)
    parts=[qr(ff.T,mode="economic",check_finite=False)[0] for ff in f]
    q=qr(np.column_stack(parts),mode="economic",check_finite=False)[0]
    qgroup=[q.T@v for v in parts]
    h=q.T@t@q; A=x@q; res=h-A.T@A
    assert max(norm(v-q@(q.T@v)) for v in parts)<1.e-9
    far=norm(t-q@h@q.T)
    true=norm(t-x.T@x)
    params=dict(slack=1.e-8*max(1.,norm(t)),far_norm2=far**2)
    result=[]
    for mode in (True,False):
        co=positive_cut(h,res,qgroup,params,mode)
        assert co['bound_Ha']<=true+1.e-9
        result.append(co);print(co,flush=True)
    a.out.write_text(json.dumps(dict(seed_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
      s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),true_E2_Ha=true,
      union_floor_Ha=far,structured_certificates=result),indent=2)+"\n")
if __name__=="__main__":
    main()
