"""Continuous independent translation boxes for coherent n318 racks."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from scipy.spatial import cKDTree
from ..ultra_318.strike import N,V20,E,PAD,fold,hv,sat_pairs,flow,standard,chrom,nail,validate,axis_lower
from ..ultra_318.cut_bank import mincut

BOXES=(17.99995,17.9844)
DUAL=((45.,(0.,0.),False,None),(-29.,(.19,.43),True,None))
TRIPLE=DUAL+((math.degrees(math.atan(1./3)),(.31,.17),False,(.37,.35,1.10)),)
RADS=(0.,.002,.005,.010,.020,.030)
CERT_PAD=4e-7
BURST=21
LIMIT=2.7

def make(L,specs):
    i0=np.array(list(itertools.product(range(-16,17),repeat=2)),float)
    I,J=i0.T;out=[];groups=[]
    for group,(a,phase,slip,band) in enumerate(specs):
        z=i0*(1.+PAD)+np.array(phase)
        if slip:
            z[:,0]+=.16*np.tanh(J/3.5)+.011*J
            z[:,1]-=.17*np.tanh(I/3.8)+.012*I
        t=np.deg2rad(a);ca,sa=np.cos(t),np.sin(t)
        R=np.array([[ca,sa],[-sa,ca]])
        e=z@R
        if band is not None:
            al,b,w=band
            # Third domain's labels are a finite nominal diagonal band;
            # translations move the entire selected group, not its labels.
            e=e[abs(e[:,1]-al*e[:,0]-b)<=w]
        q=np.c_[e+L/2,np.full(len(e),t)]
        out.append(q); groups.extend([group]*len(q))
    return np.concatenate(out),np.array(groups)

def clip_domain(P,ID,L,B):
    r=hv(P)
    low=np.maximum(B[ID,:,0],r[:,None]-P[:,:2]-CERT_PAD)
    high=np.minimum(B[ID,:,1],L-r[:,None]-P[:,:2]+CERT_PAD)
    ok=np.all(low<=high+2e-10,axis=1)
    return P[ok],ID[ok],low[ok],np.maximum(low[ok],high[ok]),np.flatnonzero(ok)

def chord_low(Q,X,lo,hi,axis):
    """Minimum of sum of chords, jointly over that tile's 1-D shift."""
    if len(X)==0:return np.zeros(len(Q))
    X=np.asarray(X)
    a=fold(Q[:,2]);s=np.sin(a);c=np.cos(a)
    outa=(c+s)*.5;ina=(c-s)*.5
    D=X[None,:]-Q[:,axis,None]
    offsets=np.stack((outa,-outa,ina,-ina),axis=1)
    events=(D[:,:,None]+offsets[:,None,:]).reshape(len(Q),-1)
    e=np.c_[lo[:,axis],hi[:,axis],np.clip(events,lo[:,axis,None],hi[:,axis,None])]
    disp=abs(D[:,None,:]-e[:,:,None])
    v=np.minimum(np.maximum(0,(outa[:,None,None]-disp)/(s*c)[:,None,None]),(1./c)[:,None,None])
    return np.min(np.sum(v,axis=2),axis=1)

def robust_markers(Q,X,Y,lo,hi):
    if not len(X) or not len(Y):return np.zeros(len(Q))
    m=(lo+hi)*.5;r=(hi-lo)*.5
    v=np.array(np.meshgrid(X,Y,indexing='ij')).reshape(2,-1).T
    V=v[:,None,:]-Q[None,:,:2]-m[None,:,:]
    theta=Q[:,2];c=np.cos(theta);s=np.sin(theta)
    z=abs(V[:,:,0]*c+V[:,:,1]*s)+r[:,0]*abs(c)+r[:,1]*abs(s)
    u=abs(-V[:,:,0]*s+V[:,:,1]*c)+r[:,0]*abs(s)+r[:,1]*abs(c)
    return np.sum(np.maximum(z,u)<.5-2*E,axis=0)

def robust_coefficient(Q,lo,hi,L,cut):
    X=np.asarray(cut['X']);Y=np.asarray(cut['Y']);R=np.asarray(cut['Rx'],bool);C=np.asarray(cut['Cy'],bool)
    assert 0<np.min(np.diff(np.r_[0.,X,L])) and np.max(np.diff(np.r_[0.,X,L]))<1.
    assert 0<np.min(np.diff(np.r_[0.,Y,L])) and np.max(np.diff(np.r_[0.,Y,L]))<1.
    U=chord_low(Q,X[~R],lo,hi,0);V=chord_low(Q,Y[C],lo,hi,1)
    m=robust_markers(Q,X[R],Y[~C],lo,hi)
    cardinal=int((~R).sum()+C.sum())
    z=np.maximum(0.,U+V+m-2.5e-7*cardinal)
    rhs=float(cardinal*L+int(R.sum())*int((~C).sum())+2.5e-7)
    return z,rhs

def pair_conflicts(Q,G,lo,hi):
    # For distinct groups choose both clipped translation intervals
    # independently: we declare a conflict only if EVERY pair overlaps.
    mid=Q[:,:2]+.5*(lo+hi)
    i,j=cKDTree(mid).query_pairs(1.415,output_type='ndarray').T
    d=mid[j]-mid[i]
    a=Q[i,2];b=Q[j,2]
    h=.5*(1+abs(np.sin(a-b))+abs(np.cos(a-b)))
    theta=np.stack((a,a+np.pi/2,b,b+np.pi/2),axis=1)
    U=np.stack((np.cos(theta),np.sin(theta)),axis=2)
    radius=(hi[i]-lo[i]+hi[j]-lo[j])*.5
    m=abs(np.einsum('nk,nak->na',d,U))+np.einsum('nk,nak->na',radius,abs(U))
    conflict=i[np.max(m,axis=1)<h-5e-7],j[np.max(m,axis=1)<h-5e-7]
    pairs=set(zip(*map(lambda a:a.tolist(),conflict)))
    for group in np.unique(G):
        k=np.flatnonzero(G==group)
        # Shared translation coordinates cannot satisfy disjoint wall
        # admissibility for two selected tiles of the same rack.
        x=(np.max(lo[k,None,:]-hi[None,k,:],axis=2)>5e-7)
        a,b=np.nonzero(np.triu(x|x.T,1))
        pairs.update(zip(k[a].tolist(),k[b].tolist()))
    return np.array(sorted(pairs),int).reshape(-1,2)

def orientation_floor(Q,L):
    h=.5*(1.+L/18)
    t=fold(Q[:,2]);s=np.sin(t);c=np.cos(t)
    return np.minimum(1/c,(c+s-h)/(s*c))

def matrix(P,G,L,B,cuts):
    Q,K,lo,hi,ids=clip_domain(P,G,L,B)
    n=len(Q)
    pairs=pair_conflicts(Q,K,lo,hi)
    row=np.repeat(np.arange(len(pairs)),2).tolist()
    col=pairs.ravel().tolist()
    W=[1.]*len(row);rhs=[1.]*len(pairs)
    def enter(z,b):
        ind=np.flatnonzero(z>1e-12);k=len(rhs)
        row.extend([k]*(1+len(ind)));col.extend([*ind,n]);W.extend([*z[ind],1.]);rhs.append(b)
    for cut in cuts:enter(*robust_coefficient(Q,lo,hi,L,cut))
    enter(np.maximum(0.,orientation_floor(Q,L)-2e-7),17*L+3e-7)
    enter(np.ones(n),L*L+3e-7)
    A=coo_array((W,(row,col)),shape=(len(rhs),n+1)).tocsc()
    return Q,K,ids,A,np.asarray(rhs),len(pairs)

def solve_lp(P,G,L,B,cuts):
    Q,K,ids,A,b,pairs=matrix(P,G,L,B,cuts)
    hi=np.r_[np.ones(len(Q)),289.]
    c=np.ones(len(hi))
    U=linprog(-c,A_ub=A,b_ub=b,bounds=list(zip(np.zeros(len(hi)),hi)),method='highs')
    assert U.success
    lam=np.maximum(0.,-np.asarray(U.ineqlin.marginals))
    slack=np.maximum(0.,c-A.T@lam)
    # Constrained objectives are audited by a nonnegative dual combination,
    # including a correction for all residual coefficient errors.
    bd=float(lam@b+slack@hi+3e-6)
    return dict(bound=bd,bank=len(Q),robust_conflicts=pairs,LP=float(-U.fun),
                dual_correction=float(slack@hi),max_tau=float(np.max(lam)),closed=bd<N)

def interval(r,n,center=None):
    if center is None:center=np.zeros((n,2))
    return np.stack((center-r,center+r),axis=2)

def partition(P,G,L,B,cuts):
    nodes=[];closed_volume=0.
    st=[(B,0,'root')]
    while st and len(nodes)<BURST:
        a,depth,name=st.pop(0)
        v=float(np.prod(a[:,:,1]-a[:,:,0]))
        r=solve_lp(P,G,L,a,cuts)
        nodes.append(dict(depth=depth,id=name,phase=a.tolist(),volume=v,**r))
        if r['closed']:
            closed_volume+=v
        elif depth<8:
            w=a[:,:,1]-a[:,:,0];d=int(np.argmax(w.ravel()))
            i,j=divmod(d,2);m=a[i,j].mean()
            b=a.copy();b[i,j,1]=m
            c=a.copy();c[i,j,0]=m
            st.append((b,depth+1,name+'0'));st.append((c,depth+1,name+'1'))
    nopen=len(st)+sum(x['depth']==8 and not x['closed'] for x in nodes)
    frontier=[(b,name) for b,depth,name in st]+[(np.asarray(x['phase']),x['id']) for x in nodes if x['depth']==8 and not x['closed']]
    return dict(nodes=nodes,root=B.tolist(),closed_volume_ratio=closed_volume/np.prod(B[:,:,1]-B[:,:,0]),
                unresolved_leaves=nopen,unresolved_volume_ratio=sum(np.prod(f[:,:,1]-f[:,:,0]) for f,_ in frontier)/np.prod(B[:,:,1]-B[:,:,0]),
                frontier=[dict(phase=x.tolist(),id=id_) for x,id_ in frontier])

def cut_at(Q,L):
    y=standard(L)
    x0,_=chrom(Q,L,0);y0,_=chrom(Q,L,1)
    xx,_=nail(Q,y,L,0);yy,_=nail(Q,xx,L,1)
    options=[]
    for x,s in ((y,y),(x0,y0),(xx,yy),(xx,y),(y,yy)):
        z=flow(Q,x,s,L)
        R,C=mincut(Q,x,s,L,True)
        cut=dict(X=x.tolist(),Y=s.tolist(),Rx=R.astype(int).tolist(),Cy=C.astype(int).tolist())
        options.append((z['bound'],cut,z))
    return sorted(options,key=lambda o:o[0])

def concrete(P,G,L,center,cuts):
    B=interval(0.,len(center),center)
    list_=list(cuts);hist=[];best=-1;Pbest=None
    for i in range(2):
        Q,K,ids,A,b,cnt=matrix(P,G,L,B,list_)
        mid=Q.copy()
        mid[:,:2]+=center[K]
        h=hv(mid)
        # Upper admits wall slack; no reported concrete core may use it.
        admissible=(np.min(np.minimum(mid[:,:2],L-mid[:,:2])-h[:,None],axis=1)>=2e-8)
        up=np.r_[admissible.astype(float),289.]
        result=milp(-np.ones(len(up)),integrality=np.ones(len(up)),
           bounds=Bounds(np.zeros(len(up)),up),constraints=LinearConstraint(A,-np.inf,b),
           options=dict(time_limit=LIMIT,mip_rel_gap=0.))
        db=getattr(result,'mip_dual_bound',None)
        r=dict(iteration=i,status=int(result.status),relaxed_count=None if result.x is None else float(-result.fun),
               relaxed_upper=None if db is None else float(-db))
        if result.x is not None:
            k=np.flatnonzero(result.x[:-1]>.5)
            q=mid[k];m=len(q)
            near=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray')
            aa,bb=near.T
            overlap=float(np.min(sat_pairs(q,q,aa,bb))) if len(near) else 1.
            r.update(tilt=m,min_pair_gap=overlap)
            if overlap>=-1e-8 and m>0:
                opts=cut_at(q,L)
                z,_,receipt=opts[0]
                r.update(physical_core=True,conditioned_cap=m+z,network=receipt,used_master_ids=ids[k].tolist())
                if m+z>best:best=m+z;Pbest=q
                for _,cut,_ in opts:list_.append(cut)
                if z+m>=N:
                    # A necessary-condition seed only, never actual count.
                    hist.append(r);break
            else:r['physical_core']=False
        hist.append(r)
        if result.x is None:break
    return dict(shift=center.tolist(),history=hist,best_conditioned_cap=best),Pbest

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('bank',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    source=json.loads(args.bank.read_text())
    out=[]
    for L in BOXES:
        baseline=next(r for r in source if r['L']==L and r['mode']=='dual_45_m29')
        cuts=baseline['cut_log'][:baseline['records'][-1]['cuts']]
        for name,specs in [('dual',DUAL),('bridge',TRIPLE)]:
            P,G=make(L,specs);ng=len(specs)
            radius=[]
            for r in RADS:
                z=solve_lp(P,G,L,interval(r,ng),cuts);radius.append(dict(radius=r,**z))
            print(L,name,'radials',[(r['radius'],round(r['bound'],6),r['closed']) for r in radius],flush=True)
            branch_r=.010 if name=='dual' else .020
            # This exact coarse-root box and deterministic bisection cover a
            # continuum, not a readout from a group of isolated phase samples.
            B=interval(branch_r,ng)
            z=partition(P,G,L,B,cuts)
            print(L,name,'partition',len(z['nodes']),z['closed_volume_ratio'],z['unresolved_leaves'],flush=True)
            test=[]
            if z['frontier']:
                # Two representative concrete phases selected by upper
                # ranking before either integer reconstruction runs.
                seeds=[]
                for leaf in z['frontier'][:28]:
                    b=np.asarray(leaf['phase']);u=b.mean(axis=2)
                    v=solve_lp(P,G,L,interval(0.,ng,u),cuts)['bound']
                    seeds.append((v,leaf['id'],u))
                seeds.sort(key=lambda t:(-t[0],t[1]))
                for v,leaf,u in seeds[:2]:
                    r,p=concrete(P,G,L,u,cuts)
                    r['phase_leaf']=leaf;r['representative_lp']=v
                    print(L,name,leaf,'exact core',v,r['best_conditioned_cap'],flush=True)
                    if p is not None:test.append((r,p))
                    else:test.append((r,None))
            rec=dict(L=L,model=name,source_cut_count=len(cuts),radials=radius,partition=z,
                     concrete=[d for d,p in test],lower=None)
            legal=[(d,p) for d,p in test if p is not None]
            if legal:
                best,p=max(legal,key=lambda item:item[0]['best_conditioned_cap'])
                W=axis_lower(p,L)
                loc=args.out/f'{L:.5f}_{name}';loc.mkdir(exist_ok=True)
                rec['lower']=validate(loc,W,len(W),L)
                rec['lower']['path']=str(loc.name+'/'+rec['lower']['file'])
                rec['lower']['conditioned_core']=best['best_conditioned_cap']
            out.append(rec)
            (args.out/'report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
