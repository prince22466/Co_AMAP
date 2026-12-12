"""Dual-ranked beam of separator topologies, followed by face-preserving sequential LP."""
import argparse, csv, gzip, hashlib, io, json
from itertools import product
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,save_candidates,bounds,side
from autoresearch.temp8.dotty_1.vacancy_relax import repair_fixed_axis, repair_uniform
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.common.score_official import verify
PAD=2e-8
SIZES=(11,28,29,39,41,54,55,68,69,70,71,83,84,86,87,88,89,90,106)
HERE=Path(__file__).parent
CORNERS=np.array(list(product([-.5,.5],repeat=2)))
def rot90(v):return np.stack((-v[...,1],v[...,0]),axis=-1)
def center(p):
    p=p.copy()
    l,b,r,t=bounds(p.tolist());L=max(r-l,t-b)
    p[:,:2]+= np.array([-.5*(r+l),-.5*(t+b)])+.5*L
    return p,L
def vrows(p):return [[format(float(v),'.17g') for v in x] for x in p]
def cert(p):
    d=multiroute(p)
    if any(v['side'] is None for v in d.values()):return None,d
    return max(float(v['side']) for v in d.values()),d
def contacts(p,r):
    n=len(p);x=p[:,:2];a=p[:,2]
    i,j=cKDTree(x).query_pairs(np.sqrt(2)+2*np.sqrt(2)*r+2e-8,output_type='ndarray').T
    ao=np.stack((a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2),axis=-1)
    vv=np.stack((np.cos(ao),np.sin(ao)),axis=-1)
    u=np.concatenate((vv,-vv),axis=1)
    rr=np.einsum('pki,pi->pk',u,x[j]-x[i])
    h=.5*(1+abs(np.sin(a[j]-a[i]))+abs(np.cos(a[j]-a[i])))+PAD
    columns=np.column_stack((2*i,2*i+1,2*j,2*j+1))
    # With per-coordinate movement r, omit a pair only when it provably never touches.
    return i,j,u,rr,h,columns
def fixed_problem(p,r):
    n=len(p);D=2*n;i,j,axes,sep,h,c=contacts(p,r);m=len(i)
    hw=np.repeat(.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))+PAD,2)
    lo=np.maximum(hw,p[:,:2].ravel()-r);hi=p[:,:2].ravel()+r
    diffhi=hi[c[:,2:]]-lo[c[:,:2]];difflo=lo[c[:,2:]]-hi[c[:,:2]]
    ymax=(np.maximum(axes,0)*diffhi[:,None,:]+np.minimum(axes,0)*difflo[:,None,:]).sum(2)
    viable=ymax>=h[:,None]-1e-10
    init=tuple(int(k) for k in sep.argmax(1))
    def solve(key):
        V=axes[np.arange(m),key]
        rows=np.r_[np.repeat(np.arange(m),4),np.repeat(m+np.arange(D),2)]
        cols=np.r_[c.ravel(),np.column_stack((np.arange(D),np.repeat(D,D))).ravel()]
        vals=np.r_[np.column_stack((V,-V)).ravel(),np.tile([1,-1],D)]
        A=coo_matrix((vals,(rows,cols)),shape=(m+D,D+1)).tocsc()
        q=linprog(np.r_[np.zeros(D),1],A_ub=A,b_ub=np.r_[-h,-hw],
                         bounds=list(zip(lo,hi))+[(0,None)],method='highs',
                         options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1})
        if not q.success:return None
        return float(q.fun),np.c_[q.x[:D].reshape(n,2),p[:,2]],-q.ineqlin.marginals[:m]
    return init,solve,viable,(i,j,axes,sep,h)
def beam(p,r,depth=3,width=4):
    init,solve,viable,(i,j,axes,sep,h)=fixed_problem(p,r)
    base=solve(init);assert base is not None
    if depth<1:return [(init,base)],(i,j,axes),dict(lp_calls=1,feasible=1,depth=0,best=base[0],root=base[0],viable_faces=int(viable.sum()))
    revisit={init};found=[(init,base)];front=found.copy()
    real_feas=1
    for d in range(depth):
        generated=[]
        for key,(L,pp,dual) in front:
            current=np.asarray(key);diff=pp[j,:2]-pp[i,:2]
            margin=np.einsum('pki,pi->pk',axes,diff)-h[:,None]
            edges=np.argsort(-dual)
            # Width-dual contact constraints, not the most tilted squares.
            act=[e for e in edges if dual[e]>1e-9 and np.any(viable[e] & (np.linalg.norm(axes[e]-axes[e,current[e]],axis=1)>1e-5))][:14]
            if not len(act):continue
            for e in act:
                for k in sorted(np.where(viable[e])[0],key=lambda k:-margin[e,k]):
                    if k==current[e] or np.linalg.norm(axes[e,k]-axes[e,current[e]])<=1e-5:continue
                    nxt=list(key);nxt[e]=k;nxt=tuple(nxt)
                    if nxt in revisit:continue
                    revisit.add(nxt)
                    v=solve(nxt)
                    if v is None:continue
                    real_feas+=1;generated.append((nxt,v))
        if not generated:break
        generated.sort(key=lambda t:(t[1][0],t[0]));front=generated[:width];found.extend(front)
    found.sort(key=lambda t:(t[1][0],t[0]))
    return found,(i,j,axes),dict(lp_calls=len(revisit),feasible=real_feas,depth=depth,best=found[0][1][0],root=base[0],viable_faces=int(viable.sum()))
def refine(p,tdat,key,widths=(.015,.009,.005,.002,.001,.0004)):
    # Exact guarantees are rechecked externally after each linear tangent proposal.
    # Sign and tile owner of each selected separating face remain fixed.
    i,j,axes=tdat; n=len(p);nq=len(i);D=3*n;idx=np.arange(nq)
    K=np.asarray(key);own=np.where((K%4)<2,i,j);other=np.where((K%4)<2,j,i)
    u0=axes[idx,K]*np.where(own==i,1,-1)[:,None]
    aa=p[:,2].copy()
    p=p.copy()
    L=max(1.,side(bounds(p.tolist())))
    good=(L,p.copy());tested=0
    for turn,h in enumerate(widths):
        v=np.column_stack((np.cos(p[:,2]),np.sin(p[:,2])))
        b=np.cos(p[own,2]-aa[own]);s=np.sin(p[own,2]-aa[own])
        u=u0*b[:,None]+rot90(u0)*s[:,None]
        vtx=v[:,None,:]*CORNERS[None,:,0,None]+rot90(v)[:,None,:]*CORNERS[None,:,1,None]
        delt=p[other,None,:2]+vtx[other]-p[own,None,:2]
        gap=np.einsum('pi,pki->pk',u,delt)-(.5+PAD)
        # -(linearized separating gap) <= current gap
        non=-np.einsum('pi,pki->pk',u,rot90(vtx[other]))
        withn=-np.einsum('pi,pki->pk',rot90(u),delt)
        C=np.column_stack((3*own,3*own+1,3*own+2,3*other,3*other+1,3*other+2))
        V=np.concatenate((np.repeat(u[:,None,:],4,axis=1),withn[:,:,None],
                           -np.repeat(u[:,None,:],4,axis=1),non[:,:,None]),axis=2)
        r0=np.repeat(np.arange(4*nq),6)
        c0=np.repeat(C,4,axis=0).ravel()
        v0=V.ravel()
        ids=np.repeat(np.arange(n),8);dirs=np.tile([0,1],4*n)
        vv=(p[:,None,:2]+vtx).ravel();av=rot90(vtx).ravel()
        r1=4*nq+np.repeat(np.arange(8*n),2);r2=4*nq+8*n+np.repeat(np.arange(8*n),3)
        c1=np.column_stack((3*ids+dirs,3*ids+2)).ravel()
        c2=np.column_stack((3*ids+dirs,3*ids+2,np.full(8*n,D))).ravel()
        v1=np.column_stack((-np.ones(8*n),-av)).ravel()
        v2=np.column_stack((np.ones(8*n),av,-np.ones(8*n))).ravel()
        M=coo_matrix((np.r_[v0,v1,v2],(np.r_[r0,r1,r2],np.r_[c0,c1,c2])),shape=(4*nq+16*n,D+1)).tocsc()
        q=linprog(np.r_[np.zeros(D),1],A_ub=M,b_ub=np.r_[gap.ravel(),vv-PAD,L-vv-PAD],
                        bounds=[(-h,h)]*D+[(-h,h)],method='highs',
                        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1})
        if not q.success:continue
        L+=q.x[-1];p+=q.x[:-1].reshape(n,3)
        tested+=1
        z,L2=repair_fixed_axis(p)
        if L2 is None:
            z,L2=repair_uniform(p)
        if L2 is not None and L2<good[0]:
            good=(L2,z.copy())
    return *good,tested
def run(job):
    n,p,r,depth,control=job;p,L=center(p)
    exact,base=cert(p)
    bat,tdy,info=beam(p,r,depth=depth)
    init,root,_,_=fixed_problem(p,r)
    root=root(init);assert root is not None
    outs=[]
    for arm,states in [('fixed',[(init,root)]),('branched',bat[:5])]:
        if arm=='branched' and depth<1:continue
        for key,(L0,seed,dual) in states:
            L2,z,total=refine(seed,tdy,key) if not control else (L0,seed,0)
            outs.append((L2,z,arm,L0,total,int(sum(a!=b for a,b in zip(key,init)))))
    out=dict(n=n,radius=r,baseline_side=exact,baseline_routes=base,search=info,arms={});winner=None
    for arm in ('fixed','branched'):
        vals=[q for q in outs if q[2]==arm];vals.sort(key=lambda t:t[0])
        if not vals:continue
        L2,q,_,L0,steps,changes=vals[0]
        exact2,checks=cert(q)
        out['arms'][arm]=dict(lp_side=L0,refit_bbox_side=L2,normal_flips=changes,refit_steps=steps,certificate_exact=exact2,parsers=checks)
        if exact2 is not None and (winner is None or exact2<winner[0]):winner=(exact2,q.copy(),arm)
    return out, winner
def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('baseline',type=Path);pa.add_argument('out',type=Path);a=pa.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    bad=np.array([[.50,.50,0],[1.55,.55,0],[2.60,.50,0],[1.55,1.56,0]])
    rec,win=run((4,bad,1.20,3,True))
    assert rec['arms']['fixed']['certificate_exact']>=3-.0001
    assert win is not None and win[0]<2.00001
    print('positive control',rec['arms']['fixed']['certificate_exact'],'→',win[0],flush=True)
    save_candidates(a.out/'control.csv',{4:vrows(win[1])})
    report=dict(baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),control=rec,runs=[],offers={})
    original={n:p for n,p in groups(a.baseline) if n in SIZES}
    data={n:np.asarray(p,float) for n,p in original.items()}
    jobs=[(n,data[n],r,3,False) for n in SIZES if n in data for r in (.19,.32)]
    offer={}
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for d,w in pool.map(run,jobs):
            n=d['n'];p=data[n]
            if n not in report.get('original_decimal_v20',{}):
                _,score,L,why=verify((n,original[n]))
                report.setdefault('original_decimal_v20',{})[n]=dict(side=L,score=score,reason=why)
            L=report['original_decimal_v20'][n]['side'];old=float(L) if L is not None else None
            report['runs'].append(d)
            info={m:[x['certificate_exact'],x['normal_flips']] for m,x in d['arms'].items()}
            print(n,d['radius'],d['search']['lp_calls'],old,info,flush=True)
            if w and old is not None and w[0]<old-1e-8 and (n not in offer or w[0]<offer[n][0]):
                gain=(old-w[0])/np.sqrt(n)
                offer[n]=w
                report['offers'][n]=dict(side=w[0],old=old,score_gain=gain,winning_arm=w[2])
                save_candidates(a.out/'offers.csv',{m:vrows(x[1]) for m,x in offer.items()})
            (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    if not offer:save_candidates(a.out/'offers.csv',{})
if __name__=='__main__':main()
