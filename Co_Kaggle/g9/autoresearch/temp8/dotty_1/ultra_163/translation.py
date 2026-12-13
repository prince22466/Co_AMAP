"""Finite fixed-bearing six-module translation diagnostic, with conservative SAT disjunctions."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from ..ultra_56.transport import h
from ..ultra_exchange.multi_exchange import gate
from ..vacancy_relax import check,repair_uniform
from .zipper import build, rot
from .. import interlock_overlay as overlays
S=Path(__file__).parent
def canonical(p,g,k,trial):
    q=p.copy()
    bias=(.022,.052,.095)[(trial//2)%3]
    for ii in (0,1):
        m=g==ii
        theta=bias*(-1.)**(ii+trial)
        st=np.array([.032*(-1.)**ii,.043*(-1.)**(ii+trial)])
        # Center before the original tooth-deletion, inferred from the build
        # splitting path rather than averaging survivors.
        source,lab,_,_=build(k,3 if k==4 else 6,k*k+2*(3 if k==4 else 6)*((3 if k==4 else 6)+1),trial,'zipper')
        c=source[lab==ii,:2].mean(axis=0)
        q[m,:2]=(q[m,:2]-c)@rot(-theta)+c-st
        q[m,2]-=theta
    return q
def translate(p,g,L,limit,zero_witness=False):
    k=int(max(g))+1;D=2*k;dim=D
    z=p[:,:2];a=p[:,2]
    w=h(a)
    pad=2e-8
    low=np.array([-L/2-np.min(z[g==u]-w[g==u,None],axis=0)-pad for u in range(k)]).ravel()
    high=np.array([L/2-np.max(z[g==u]+w[g==u,None],axis=0)+pad for u in range(k)]).ravel()
    if any(low>high):return dict(status='wall-span'),None
    cols=[];rows=[];data=[];bl=[];bh=[]
    def add(cc,dd,ll,hh=np.inf):
        idx=len(bl);bl.append(ll);bh.append(hh);cols.extend(cc);data.extend(dd);rows.extend([idx]*len(cc))
    total=0;direct=0
    witness=set()
    units=np.c_[np.cos(a),np.sin(a)]
    perp=lambda x:np.array([-x[1],x[0]])
    for i,j in itertools.combinations(range(len(p)),2):
        ia,ja=int(g[i]),int(g[j])
        if ia==ja:continue
        J=[2*ia,2*ia+1,2*ja,2*ja+1]
        l=low[J];u=high[J];d=z[j]-z[i]
        H=.5+float(h(a[i]-a[j]))-pad
        U=np.stack((units[i],perp(units[i]),units[j],perp(units[j])))
        U=np.r_[U,-U]
        co=np.c_[-U,U]
        rhs=H-U@d
        mn=(np.maximum(co,0)*l+np.minimum(co,0)*u).sum(axis=1)
        mx=(np.maximum(co,0)*u+np.minimum(co,0)*l).sum(axis=1)
        if any(mn>=rhs):continue
        maybe=np.flatnonzero(mx>=rhs-1e-10)
        if len(maybe)==0:return dict(status='forced-pair',pair=[i,j],modules=[ia,ja],best_slack=float(max(mx-rhs))),None
        total+=1
        if len(maybe)==1:
            t=maybe[0];add(J,co[t],rhs[t]);direct+=1
        else:
            ids=[]
            for t in maybe:
                M=max(0.,rhs[t]-mn[t])+1e-10
                add([*J,dim],[*co[t],-M],rhs[t]-M);ids.append(dim);dim+=1
            add(ids,[1.]*len(ids),1.)
            if zero_witness:
                kk=int(np.argmin(rhs[maybe]));assert rhs[maybe[kk]]<=1e-10
                witness.add(ids[kk])
    matrix=coo_matrix((data,(rows,cols)),shape=(len(bl),dim)).tocsc()
    if zero_witness:
        x=np.zeros(dim);x[list(witness)]=1
        wx=matrix@x
        assert np.min(np.r_[wx-bl,bh-wx])>=-1e-9
        assert np.max(low)<=0<=np.min(high)
        return dict(status='explicit-witness',pair_count=total,direct=direct,binaries=dim-D),p
    out=milp(np.zeros(dim),integrality=np.r_[np.zeros(D),np.ones(dim-D)],bounds=Bounds(np.r_[low,np.zeros(dim-D)],np.r_[high,np.ones(dim-D)]),constraints=LinearConstraint(matrix,bl,bh),options=dict(time_limit=limit,mip_rel_gap=0.))
    R=dict(status=int(out.status),pair_count=total,direct=direct,binaries=dim-D,message=out.message,nodes=getattr(out,'mip_node_count',None))
    if out.x is None:return R,None
    q=p.copy();q[:,:2]+=out.x[:D].reshape(k,2)[g]
    return R,q

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True);a.add_argument('--resume',action='store_true')
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    p,g,L,_=build(4,3,40,4,'zipper')
    p=canonical(p,g,4,4)
    state,q=translate(p,g,L+3e-7,5.,True)
    assert q is not None, state
    r,s=check(repair_uniform(q)[0]);assert s is not None and s<6.82844
    data=dict(control=state|dict(legal=gate(o/'translation_control40.csv',40,r)),cases=[],target=12.98)
    if arg.resume and (o/'receipt.json').exists():data=json.loads((o/'receipt.json').read_text())
    seen={(r['trial'],r['arm']) for r in data['cases']}
    overlays.PAD=-2e-8
    O=overlays.ChunkedOverlay()
    for t in [0,4,8]:
        for arm in ('zipper','straight'):
            if (t,arm) in seen:continue
            p,g,L,_=build(9,6,163,t,arm)
            blocked=[]
            for i,j in itertools.combinations(range(6),2):
                fit,done,edges=overlays.fit(O,p[g==i],p[g==j],12.98)
                if done and fit is None:blocked.append([i,j,edges])
            if blocked:state,q=dict(status='empty-relative-domain',pairs=blocked,guard=overlays.PAD),None
            else:state,q=translate(p,g,12.98,3.0)
            state.update(trial=t,arm=arm)
            if q is not None:
                rows,w=check(repair_uniform(q)[0])
                if rows is not None:
                    state.update(repaired=w,route=gate(o/f'translate_{t}_{arm}.csv',163,rows))
            print(dict(state),flush=True)
            data['cases'].append(state)
            (o/'receipt.json').write_text(json.dumps(data,indent=2))
    O.close()
    p,g,L,_=build(9,6,163,0,'zipper')
    p=canonical(p,g,9,0)
    r,s=check(repair_uniform(p)[0])
    data['bare_scaffold']=dict(width=s,route=gate(o/'bare_scaffold163.csv',163,r))
    (o/'receipt.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()
