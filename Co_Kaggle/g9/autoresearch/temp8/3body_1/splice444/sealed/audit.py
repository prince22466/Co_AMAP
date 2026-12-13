"""Only the two retained [2,12] saved witnesses, no new cut or positional fit.
The matching here fixes common comparison labels; they are not historical tile IDs.
"""
import json
from pathlib import Path
import sys
import math
import numpy as np
from scipy.spatial import cKDTree
from material import (source, parents, folded, transform, ensure, gaps, BOUND, certify,
                      spans)
from closure import Pair, members

EPS=1e-7


def compare(a,b):
    # Euclidean nearest-neighbor displacement after center-of-box registration.
    # Since each center set has separation >=1, distances <.5 give a unique match.
    def centered(q):
        lo,hi=spans(q)
        p=q.copy()
        p[:,:2]-=.5*(lo+hi)
        return p
    a,b=centered(a),centered(b)
    pieces=[]
    for op in range(8):
        other=transform(b, rx=(op>=4), turns=op%4)
        d,j=cKDTree(other[:,:2]).query(a[:,:2])
        db,_=cKDTree(a[:,:2]).query(other[:,:2])
        y=folded(a[:,2]-other[j,2])
        strong=folded(a[:,2])>np.radians(1)
        def summary(mask):
            h=d[mask]
            return dict(n=len(h),mean=float(h.mean()),maximum=float(h.max()),
                        moved={str(e):int((h>e).sum()) for e in [1e-6,1e-4,.001,.01,.05,.1,.25,.5]},
                        yaw_or_move_1e_6=int(((h>1e-6)|(y[mask]>1e-6)).sum()))
        pieces.append(dict(op=op,hausdorff=float(max(d.max(),db.max())),all=summary(np.ones(len(a),bool)),
                           steep=summary(strong)))
    return dict(hausdorff_per_op=[p['hausdorff'] for p in pieces],
                minimum=min(pieces,key=lambda p:p['hausdorff']),
                least_steep_change=min(pieces,key=lambda p:(p['steep']['yaw_or_move_1e_6'],p['hausdorff'])))


def stats(p,core,record):
    U=int(record['A'],16)
    z=p.choose(U)
    keep=np.zeros(p.n,bool)
    keep[list(members(U))]=True
    a,b=p.a,p.b[p.m]
    mixed=np.where(keep[:,None],a,b)
    selected_core=np.where(keep,core,core[p.m])
    i,j=np.triu_indices(444,1)
    ga,gb,g=(gaps(q,q,i,j) for q in (a,b,mixed))
    switch=keep[i]^keep[j]
    corelink=selected_core[i]|selected_core[j]
    yaw=folded(mixed[:,2])
    tilted=yaw>math.radians(1)
    flat=yaw<math.radians(.0001)
    tilt=tilted[i]|tilted[j]
    boundary=(flat[i]&tilted[j])|(flat[j]&tilted[i])
    delta=np.linalg.norm(a[:,:2]-b[:,:2],axis=1)
    dyaw=folded(a[:,2]-b[:,2])
    def counts(mask):
        return dict(all=int(mask.sum()),nonflat=int((mask&tilt).sum()),
                    mixed_bearing=int((mask&boundary).sum()),
                    same_core= int((mask&selected_core[i]&selected_core[j]).sum()),
                    core_incident=int((mask&corelink).sum()))
    result=dict(body_count_A=int(keep.sum()),core_A=int((keep&core).sum()),
                core_B=int((~keep&core[p.m]).sum()),steep=int(tilted.sum()),
                all_steep_angle_degrees=[float(math.degrees(x)) for x in sorted(set(yaw[tilted]))][:12],
                retained_A_nontrivial=int((keep&core&((delta>.001)|(dyaw>.001))).sum()),
                retained_B_nontrivial=int((~keep&core[p.m]&((delta>.001)|(dyaw>.001))).sum()))
    for eps in [EPS,.000437,.002]:
        changed=(g<=eps)&switch
        result[str(eps)]=dict(contacts=counts(g<=eps),across_labels=counts(changed),
          across_physically_changed=counts(changed&(delta[i]>.0001)&(delta[j]>.0001)),
          new_vs_both=counts((g<=eps)&(ga>eps)&(gb>eps)),
          lost_vs_both=counts((g>eps)&(ga<=eps)&(gb<=eps)))
    lost=(ga<=EPS)&(gb<=EPS)&(g>EPS)
    result['omitted_common_contact']=[dict(A=[int(i[q]),int(j[q])],gap=float(g[q]))
                                     for q in np.flatnonzero(lost)]
    h=.5*(abs(np.cos(mixed[:,2]))+abs(np.sin(mixed[:,2])))[:,None]
    lo,hi=spans(mixed)
    result['nearest_steep_wall']=float(min((mixed[:,:2]-lo-h)[tilted].min(),
                                          (hi-mixed[:,:2]-h)[tilted].min()))
    witness=record['detail']
    if len(witness)==4:
        u,v,k,l=witness
        ensure(keep[u] and keep[v] and not keep[p.inv[k]] and not keep[p.inv[l]],'retention')
        x,y,c,d=p.a[u,:2],p.a[v,:2],p.b[k,:2],p.b[l,:2]
        def orient(a,b,c):
            return float((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
        det=[orient(x,y,c),orient(x,y,d),orient(c,d,x),orient(c,d,y)]
        ensure(det[0]*det[1]<0 and det[2]*det[3]<0 and min(map(abs,det))>1.e-6,'proper')
        result['determinants']=det
    else:
        dx,dy,t=witness
        ensure((keep==(a[:,0]*dx+a[:,1]*dy<=t)).all() and
               (keep==(b[:,0]*dx+b[:,1]*dy<=t)).all(),'cut')
    return z, result, mixed


def main(csv,receipt):
    log=json.loads(Path(receipt).read_text())
    a,core,end,info=source(csv)
    ensure(log['source']==info,'source record')
    saved=next(r for r in log['records'] if r['pair']==[2,12])
    parents_by_id={i:q for i,q in enumerate(parents(a)) if i in (2,12)}
    p=Pair(parents_by_id[2],parents_by_id[12],core,end)
    out={}
    retained={}
    aligned={}
    for arm in ('crossed','straight'):
        z,out[arm],aligned[arm]=stats(p,core,saved[arm])
        retained[arm]=z
        ensure(log['first'][arm]==dict(pair=[2,12],replay=certify(z,BOUND)),arm)
        out[arm]['vs_A']=compare(z,p.a)
        out[arm]['vs_B']=compare(z,p.b)
    out['crossed_vs_straight']=compare(retained['crossed'],retained['straight'])
    u,v=aligned['crossed'],aligned['straight']
    ensure(np.max(np.linalg.norm(u[:,:2]-v[:,:2],axis=1))<.5,'same nearest labels')
    yawchange=folded(u[:,2]-v[:,2])
    t=folded(u[:,2])>np.radians(1)
    ensure(np.array_equal(t,folded(v[:,2])>np.radians(1)),'same steep labels')
    d=u[t,:2]-v[t,:2]
    h=np.c_[np.cos(u[t,2]),np.sin(u[t,2])]
    info=out['crossed_vs_straight']
    info['angle_change_gt_1e_6']=int((yawchange>1e-6).sum())
    info['changed_steep_local_axis_projections_gt_0_001']=[
        int((abs((basis*d).sum(axis=1))>.001).sum()) for basis in [h,h[:,::-1]*[1,-1]]]
    i,j=np.triu_indices(444,1)
    gu,gv=gaps(u,u,i,j),gaps(v,v,i,j)
    for eps in (EPS,.000437,.002):
        diff={}
        for arm,mask in [('crossed',(gu<=eps)&(gv>eps)),('straight',(gv<=eps)&(gu>eps))]:
            diff[arm]=dict(all=int(mask.sum()),steep=int((mask&(t[i]|t[j])).sum()),
                           both_steep=int((mask&t[i]&t[j]).sum()))
        info[str(eps)]=diff
    return out


if __name__=='__main__':
    print(json.dumps(main(sys.argv[1],sys.argv[2]),indent=2,sort_keys=True))
