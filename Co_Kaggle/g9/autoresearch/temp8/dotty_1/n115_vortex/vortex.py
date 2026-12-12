"""Noncommuting whole-box shear loop and exact n115 material compatibility."""
import argparse, csv, hashlib, io, json, math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from autoresearch.common.geometry import bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import donors,exact,sha,S13,wrap
WIDS=(10.999999,10.992)
DONORS=(109,110)
TRIALS=3
MIP_SECONDS=5.
G=3e-8
def centered(R):
    q=np.asarray(R,float).copy()
    a,b,c,d=bounds(q);q[:,:2]-=[(a+c)/2,(b+d)/2]
    q[:,:2]*=1+2e-7
    return q
def grid(W,tr):
    if tr<=1:a,b=11,11
    else:a,b=12,10
    # True units, no site or a tile is shrunk; out-of-wall poses discarded.
    x=np.linspace(-W/2+.5+7e-6,W/2-.5-7e-6,a)
    y=np.linspace(-W/2+.5+7e-6,W/2-.5-7e-6,b)
    return np.array([(u,v,0.)for u in x for v in y])
def flow(Q,steps):
    q=Q.copy()
    J=np.tile(np.eye(2),(len(q),1,1))
    for k,mag,freq,phase in steps:
        u=q[:,1-k]*freq+phase
        q[:,k]+=mag*np.sin(u)
        J[:,k,:]+=(mag*freq*np.cos(u))[:,None]*J[:,1-k,:]
    rot=np.arctan2(J[:,1,0]-J[:,0,1],J[:,0,0]+J[:,1,1])
    q[:,2]=wrap(q[:,2]+rot)
    d=float(np.max(abs(np.linalg.det(J)-1)))
    assert d<1.6e-13
    return q,d
def bank(donor,W,tr,mode):
    synth=grid(W,tr)
    Z=np.r_[donor,synth]
    phases=(.137+tr*.21,.473+tr*.37)
    freq=(2*math.pi/W*(2 if tr<2 else 3),2*math.pi/W*(2 if tr%2==0 else 3))
    cfg=[(0.13,.19),(.20,-.26),(.30,.37),(.40,-.42),(.53,.57)]
    trial=[]
    qo=[Z.copy()]
    seen=set()
    for i,(a,b) in enumerate(cfg):
        p0,f0=phases[0]+i*.39,freq[0]
        p1,f1=phases[1]-i*.35,freq[1]
        modeV=[(0,a,f0,p0),(1,b,f1,p1),(0,-a,f0,p0),(1,-b,f1,p1)]
        v,eta=flow(Z,modeV);v_rms=float(np.mean(np.sum((v[:,:2]-Z[:,:2])**2,axis=1))**.5)
        direction=i%2;freq_i=(f0,f1)[direction];phase_i=(p0,p1)[direction]
        base=np.sin(Z[:,1-direction]*freq_i+phase_i)
        modeC=[(direction,v_rms/np.mean(base**2)**.5,freq_i,phase_i)]
        q,err=(v,eta)if mode else flow(Z,modeC)
        dx=q[:,:2]-Z[:,:2]
        sc=float(np.mean(np.sum(dx*dx,axis=1))**.5);assert abs(sc-v_rms)<1e-13
        trial.append(dict(rms_center_motion=sc,median_abs_bearing_change=float(np.median(abs(wrap(q[:,2]-Z[:,2])))),jacobian_det_error=err))
        qo.append(q)
    kinds=[];ids=[];pos=[]
    for k,Q in enumerate(qo):
        h=.5*(abs(np.cos(Q[:,2]))+abs(np.sin(Q[:,2])))
        good=abs(Q[:,:2]).max(axis=1)+h < W/2-2e-6
        for j in np.flatnonzero(good):
            code=tuple(np.round([*Q[j,:2],float(wrap(Q[j,2]))],6))
            if code in seen:continue
            seen.add(code);pos.append(Q[j]);kinds.append(k);ids.append(j)
    return np.asarray(pos),np.asarray(ids),np.asarray(kinds),trial
def graph(p):
    z=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=z.T;u=p[j,:2]-p[i,:2];a,b=p[i,2],p[j,2]
    h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    def d(t):
        c,s=np.cos(t),np.sin(t)
        return np.maximum(abs(c*u[:,0]+s*u[:,1]),abs(c*u[:,1]-s*u[:,0]))
    delta=h-np.maximum(d(a),d(b))
    return z[delta>1e-8],z[delta>G]
def bitadj(n,E):
    adj=[0]*n
    for i,j in E:
        i=int(i);j=int(j)
        adj[i]|=1<<j;adj[j]|=1<<i
    return adj
def indices(mask):
    while mask:
        b=mask&-mask;yield (b.bit_length()-1);mask-=b
def clique_partition(n,E,order):
    A=bitadj(n,E);rank=np.empty(n,dtype=int);rank[order]=np.arange(n)
    left=(1<<n)-1;labels=np.full(n,-1,dtype=int);k=0
    for i in order:
        bit=1<<int(i)
        if not (left&bit):continue
        labels[i]=k;left^=bit;common=A[i]&left
        while common:
            j=min(indices(common),key=lambda j:rank[j])
            labels[j]=k;left^=1<<j;common &= left&A[j]
        k+=1
    assert (labels>=0).all()
    return labels,k
def greedy(N,E,root,ids,kind,n,seed):
    A=bitadj(N,E);allset=(1<<N)-1
    rng=np.random.default_rng(seed)
    ps=sum(1<<int(i)for i in root)
    assert all(not A[i]&ps for i in root)
    def fill(K,weight):
        # Start from actual in-box material; reservoir poses must win a
        # globally compatible exchange. Destruction is by random donors from
        # across the box rather than around one insertion site.
        live=allset^K
        for k in indices(K):live &= ~A[k]
        while live:
            j=min(indices(live),key=lambda j:(A[j]&live).bit_count()+weight[j])
            K|=1<<j;live &= ~((1<<j)|A[j])
        return K
    out=fill(ps,rng.random(N)*.45)
    for k in range(120):
        avail=list(indices(out))
        r=float(k%6)/5
        size=(1,3,6,9,15,28)[k%6]
        D=rng.choice(avail,size=min(size,len(avail)),replace=False)
        s=out
        for j in D:s^=1<<int(j)
        x=fill(s,rng.random(N)*.9-.04*(ids<n)-.03*(kind>0))
        if x.bit_count()>out.bit_count()or (x.bit_count()==out.bit_count()and rng.random()<.30):out=x
    return np.array(list(indices(out)),dtype=int)
def solve(d,p,ids,kind,n,W,tr,mode):
    n0=len(p)
    E,B=graph(p);degree=np.bincount(B.ravel(),minlength=n0)
    rng=np.random.default_rng(814186+18681*tr)
    labels,cap=None,n0+1
    for j in range(4):
        order=np.argsort(-degree+(rng.random(n0)*4 if j else 0.),kind='stable')
        L,C=clique_partition(n0,B,order)
        if C<cap:labels,cap=L,C
    i,j=B.T
    r=set(map(tuple,B))
    # Independent proof that each stored clique consists only of
    # strictly positively overlapping true units.
    for k in range(cap):
        x=np.flatnonzero(labels==k)
        assert all((u,v)in r for z,u in enumerate(x)for v in x[z+1:])
    a,b=E.T
    else_edges=E[labels[a]!=labels[b]]
    clq=np.bincount(labels,minlength=cap)>=2
    ex=np.r_[cap+np.repeat(np.arange(len(else_edges)),2),labels[clq[labels]]]
    ey=np.r_[else_edges.ravel(),np.flatnonzero(clq[labels])]
    G0=coo_matrix((np.ones(len(ex)),(ex,ey)),shape=(cap+len(else_edges),n0)).tocsc()
    anchors=np.flatnonzero((kind==0)&(ids<n))
    S=greedy(n0,E,anchors,ids,kind,n,462631+tr*16745)
    # Same time limit, physical graph and cardinality gate in both arms.
    # No claim of infeasibility based on timeout.
    sol=milp(-np.ones(n0),integrality=np.ones(n0),bounds=Bounds(0,1.),
           constraints=(LinearConstraint(G0,-np.inf,1.),LinearConstraint(np.ones((1,n0)),len(S),np.inf)),
           options={'time_limit':MIP_SECONDS,'mip_rel_gap':0.,'threads':1})
    sg=len(S)
    if sol.x is not None:
        p0=np.flatnonzero(np.rint(sol.x).astype(bool))
        if len(p0)>len(S):S=p0
    bit=np.zeros(n0,dtype=bool);bit[S]=True
    assert not (bit[a]&bit[b]).any(),(n,W,tr,mode)
    A=dict(optional_poses=n0,known_originals_included=int(len(anchors)),greedy=int(sg),selected=int(len(S)),
           guarded_bank_upper=cap,mip_status=int(sol.status),mip_time_limit=MIP_SECONDS,
           mip_upper=None if not hasattr(sol,'mip_dual_bound') or sol.mip_dual_bound is None else -float(sol.mip_dual_bound),
           distinct_flowed_pose_selected=int(np.count_nonzero(kind[S]>0)),
           distinct_synthetic_selected=int(np.count_nonzero(ids[S]>=n)),
           selected_pose_blocks=[int(i)for i in kind[S]],
           selected_labels=[int(i)for i in ids[S]],strict_collision_edges=len(B),
           fraction_covered_in_guarded_cliques=float(1.-np.count_nonzero(~clq[labels])/n0))
    return A,p[S]
def run(args):
    n,q,W,tr=args;ds=[]
    for mode in (0,1):
        p,ids,kind,transform=bank(q,W,tr,mode)
        z,t=solve(q,p,ids,kind,n,W,tr,mode)
        z.update(arm=('vortex'if mode else 'commuting_shear'),transform=transform)
        ds.append((z,t))
    return n,W,tr,ds
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True);assert sha(z.baseline)==S13
    spec=dict(n=115,continue_min_exact=111,donors=DONORS,widths=WIDS,trials=TRIALS,match='same RMS displacement, five alternate charts + identity',
              required_for_followon='actual >110 at tested size, no auto fitter',target_input=False,mip_seconds_per_case=MIP_SECONDS,cores=2)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    P={n:centered(r)for n,r in donors(z.baseline).items()}
    J=[(n,P[n],w,t)for n,w,t in product(DONORS,WIDS,range(TRIALS))]
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(run,J))
    d=dict(spec=spec,runs=[])
    for n,W,tr,ds in R:
        arms=[]
        for r,q in ds:
            # Numeric verification ends the experiment; no post-fit.
            cert=exact(q+np.array([W/2,W/2,0.]),W,D, f'n{n}_{W}_{tr}_{r["arm"]}')
            assert cert['side'] and cert['side']<W
            r['witness']=cert;arms.append(r)
        d['runs'].append(dict(n=n,width=W,trial=tr,arms=arms))
    (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
