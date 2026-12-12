"""n794: matched axial seat transfer, independent pressure guard, all-pair paid openings."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=28.676107141180640
L=28.681107141180640
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='794'])

CLEAN=A.copy()
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
N=len(A)
np.set_printoptions(precision=6,suppress=True,linewidth=150)
def contacts(P=A,reach=1.415):
    pairs=cKDTree(P[:,:2]).query_pairs(reach,output_type='ndarray')
    i,j=pairs.T
    vec=P[j,:2]-P[i,:2]
    a=P[i,2];b=P[j,2]
    AN=np.stack([a,a+np.pi/2,b,b+np.pi/2],1);axes=np.stack([np.cos(AN),np.sin(AN)],2)
    pr=np.einsum('iab,ib->ia',axes,vec)
    axes*=np.sign(pr[:,:,None])
    pr=abs(pr)
    C=(np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    H=.5*(1+C)
    M=np.argmax(pr,1)
    return i,j,axes,pr-H[:,None],M,np.rad2deg(abs((a-b+np.pi/4)%(np.pi/2)-np.pi/4))
i,j,axes,pr,M,dab=contacts()
gap=pr.max(1);touch=gap<1e-6
deg=np.bincount(np.r_[i[touch],j[touch]],minlength=N)

from autoresearch.common.score_official import verify
import io,pandas as pd
def raw():
    with baseline.open() as f:
        rows=[r for r in csv.DictReader(f) if r["n"]=="794"]
    keys=['x','y','angle']
    assert [int(r['square_id'])for r in rows]==list(range(N))
    d=[[r[k]for k in keys]for r in rows]
    D={'decimal':d,'python':[[repr(float(x))for x in r]for r in d]}
    src=','.join(keys)+'\n'+'\n'.join(','.join(t)for t in d)+'\n'
    for k,t in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        buf=pd.read_csv(io.StringIO(src),float_precision=t).to_csv(index=False)
        D[k]=pd.read_csv(io.StringIO(buf),dtype=str)[keys].values.tolist()
    result={k:verify((794,v))for k,v in D.items()}
    assert abs(float(result['decimal'][2])-L)<1.e-12
    return dict(raw_sha=hashlib.sha256(src.encode()).hexdigest(),routes=result)

from scipy.optimize import linprog
from scipy.sparse import coo_matrix
def lock(drop,rr=.02,ang=.0,eps=0.,load=-1):
    hs=hv(A)
    dat=[];rows=[];cols=[];b=[];names=[]
    def add(c,d,rhs,name):
        rows.extend([len(b)]*len(c));cols.extend(c);dat.extend(d);b.append(rhs);names.append(name)
    for k in range(N):
        if k in drop:continue
        for t in (0,1):
            add([2*k+t],[-1.],A[k,t]-hs[k]+ang,('lo',k,t))
            add([2*k+t,2*N],[1.,-1.],L-A[k,t]-hs[k]+ang,('hi',k,t))
    # Any reorientation ≤ang radians covers a same-centered square of side 1-ang
    # at original bearing. SAT alternatives for these smaller proxies.
    for k in np.flatnonzero(gap<.012):
        u,v=i[k],j[k]
        if u in drop or v in drop:continue
        face=axes[k,M[k]];x,y=face
        if rr>0.:
            hs0=pr[k]+1.208*ang+1e-10
            cand=hs0+2*rr*abs(axes[k]).sum(1)>=-1e-10
            z=(hs0+2*rr*abs(axes[k]-face).sum(1))[cand].max()
        else:z=gap[k]-(eps if load in (u,v) and touch[k]else 0)
        add([2*u,2*u+1,2*v,2*v+1],[x,y,-x,-y],z,('pair',int(u),int(v)))
    mat=coo_matrix((dat,(rows,cols)),shape=(len(b),2*N+1)).tocsr()
    c=np.zeros(2*N+1);c[-1]=1.
    res=linprog(c,mat,b,bounds=[(-rr,rr)]*(2*N)+[(-1,1)] if rr>0 else (None,None),
                options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    assert res.success
    y=np.maximum(0,-res.ineqlin.marginals)
    if rr==0:
        return dict(width_change=float(res.fun),coefficient=float(res.fun/eps),
                    priced_faces=[(name,float(w))for name,w in zip(names,y)
                                  if name[0]=='pair'and load in name[1:]])
    # Validate a lower bound with rounded integer coefficients and nonnegative
    # multipliers. Every RHS gets another 1e-10 outward allowance, larger than
    # 5 coefficient roundings times their variable limits.
    K=10**12
    z=[0]*(2*N)+[K*K];rhs=0
    proof=[]
    for t,wt in enumerate(y):
        iw=round(float(wt)*K)
        if iw==0:continue
        row=mat.getrow(t)
        for col,val in zip(row.indices,row.data):
            z[col]+=iw*round(float(val)*K)
        rhs+=iw*(round(float(b[t])*K)+100)
        proof.append([*names[t],iw])
    ir=round(rr*K)
    assert abs(ir/K-rr)<1.e-14
    lower=(-K*rhs-K*abs(z[-1])-ir*sum(map(abs,z[:-1])))/(K**3)
    assert lower<=res.fun+1e-10 and lower>-.005
    return dict(radius=rr,bearing_degrees=float(np.degrees(ang)),remaining=N-len(drop),
                nonzero=len(proof),delta_floor=lower,side_floor=lower+L,weights_times_1e12=proof)

arms={250:[[249,248,247,246],[241,240,239,238]],179:[[178,177,176,175],[170,169,168,167]]}
def drop(x):return set([x]+sum(arms[x],[]))

from scipy.optimize import linprog
def build(k,rad=.125,guard=0.):
    # z = six translations, one radial opening. All other centers prescribed.
    N=len(A)
    g=1.+guard
    C=A.copy()
    C[k,2]-=A[250,2]
    C[:,:2]=A[:,:2]*g+guard
    d=A[:,:2]-A[k,:2]
    V=d/(.36+(d*d).sum(axis=1)[:,None])**.4
    H=np.zeros((N,2,7));H[:,:,6]=V
    rows=[[k],*arms[k]]
    for r,idx in enumerate(rows):
        H[idx]=0.
        H[idx,:,2*r:2*r+2]=np.identity(2)
    pick=np.array(sorted(drop(k)))
    pairs=[]
    for a in pick:
        for b in np.flatnonzero(np.linalg.norm(d-d[a],axis=1)<2.4):
            if a!=b and (b>a or b not in pick):pairs.append((a,b))
    p,q=np.array(pairs).T
    aa,bb=C[p,2],C[q,2]
    ca=np.stack([aa,aa+np.pi/2,bb,bb+np.pi/2],1)
    ca=np.c_[ca,ca+np.pi]
    axes=np.stack([np.cos(ca),np.sin(ca)],2)
    delta=C[q,:2]-C[p,:2]
    rhs=np.einsum("maj,mj->ma",axes,delta)-.5*(1+abs(np.sin(aa-bb))+abs(np.cos(aa-bb)))[:,None]-guard*.5
    mat=np.einsum('maj,mjl->mal',axes,H[p]-H[q])
    return C,H,np.array(pairs),mat,rhs
def basic(k,rad=.125,guard=1.e-7):
    C,H,pairs,m,r=build(k,rad,guard)
    sel=np.argmax(r,axis=1);idx=np.arange(len(sel))
    x=linprog([0]*6+[1],m[idx,sel],r[idx,sel],bounds=[(-rad,rad)]*6+[(0,.125)],options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    assert x.success and max(abs(x.x))<.125
    P=C.copy();P[:,:2]+=H@x.x
    return x.x,P

from itertools import product
def death(k,tau=.00375,smax=0.):
    _,_,pairs,m,r=build(k)
    # Release everything except the following four outside links and strip/junction interface.
    blocks={250:[(238,229),(238,237),(250,296),(250,258),(241,250),(250,295)],
            179:[(179,171),(179,187),(175,166),(175,174),(178,179)]}
    edges=blocks[k]
    if tau>0:edges=edges[:-1] if k==250 else edges[:2]
    # Under-approximate each as side 1-2*tau by granting > actual support erasure.
    lo=np.array([-.125]*6+[-.01]);hi=np.array([.125]*6+[smax])
    z=[];report=[]
    for edge in edges:
        t=np.flatnonzero((pairs==edge).all(1))[0]
        form=m[t];limit=r[t]+2.415*tau+1.e-9
        minv=np.where(form<0,form*hi,form*lo).sum(1)
        options=np.flatnonzero(minv<limit+1.e-8)
        keep=[]
        for a in options:
            if len(keep)and np.min([np.max(abs(form[a]-form[b]))+abs(limit[a]-limit[b])for b in keep])<1e-10:continue
            keep.append(a)
        z.append([(form[a],limit[a],a)for a in keep])
        report.append([edge,list(map(int,keep))])
    gaps=[];certs=[]
    for sel in product(*z):
        rows,rhs,choices=zip(*sel);rows=np.array(rows);rhs=np.array(rhs)
        A=np.vstack([rows,np.eye(7),-np.eye(7)])
        b=np.r_[rhs,hi,-lo]
        g=linprog(b,A_eq=np.vstack([A.T,np.ones(len(b))]),b_eq=np.r_[np.zeros(7),1.],bounds=(0,None),options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
        assert g.success
        weights=np.maximum(g.x,0)
        residual=weights@A
        margin=np.sum(np.where(residual<0,residual*hi,residual*lo))-weights@b
        gaps.append(float(margin))
        assert margin>1.e-7
        certs.append(dict(choice=list(map(int,choices)),weights=weights.tolist(),residual_adjusted_gap=margin))
    return dict(max_opening_excluded=smax,min_opening=-.01,face_erosion=tau,
                conflicts=report,adverse_branches=len(gaps),least_gap=min(gaps),certificates=certs)

def full_pairs(P):
    assert len(P)==794
    a,b=np.triu_indices(794,1)
    g=sat_pairs(P,P,a,b)
    return dict(pairs=len(a),minimum=float(g.min()),pair=[int(a[g.argmin()]),int(b[g.argmin()])])
def physical(path,P):
    P=P.copy()
    P[:,:2]+=2.e-7-verts(P).min((0,1))
    w=float(verts(P).max()+2.e-7)
    assert verts(P).min()>1.9e-7
    pairs=full_pairs(P)
    assert pairs['minimum']>4e-8
    Z=audit_control(path,P,w)
    assert Z['n']==794 and len(Z['routes'])==4 and Z['side']<w
    return dict(verification=Z,sat=pairs,sha256=sha(path/Z['file']))
def record(k):
    d=np.linalg.norm(A[:,:2]-A[k,:2],axis=1)
    idx=touch&((i==k)|(j==k))
    return dict(degree=int(deg[k]),location=A[k,:2].tolist(),
                wall_center_distance=float(np.minimum(A[k,:2],L-A[k,:2]).min()),
                angular_delta_degrees=dab[idx].tolist(),ring_including_self=[int((d<r).sum())for r in(1.5,3,4)],
                price=lock(set(),rr=0.,eps=.0001,load=k))
def run(out):
    assert len(A)==794 and touch.sum()==2330 and (touch&(dab<.1)).sum()==2149 and (touch&(dab>5)).sum()==51
    s=raw()
    s['sat']=full_pairs(CLEAN)
    info=dict(pins=pins,source=s,incumbent=L,material=W,
              near_pairs=int(touch.sum()),aligned_pairs=int((touch&(dab<.1)).sum()),
              divergent_pairs=int((touch&(dab>5)).sum()))
    info['pricing']=rates={str(k):record(k)for k in (154,250,179)}
    assert rates['250']['price']['coefficient']>rates['154']['price']['coefficient']
    assert rates['250']['ring_including_self']==rates['179']['ring_including_self']
    # Price without conditioning on a lucky LP dual basis. Now *delete* both
    # patches in the width screen; even this weaker problem misses material.
    released=drop(250)|drop(179)
    assert len(released)==18
    info['deleted_only_for_bound']=sorted(released)
    info['independent_width_screen']=[lock(released,rr=r,ang=np.deg2rad(t))
        for r,t in ((.030,.003),(.020,.007))]
    # A guarded unchanged reference fixes the known default parser issue;
    # neither that padding nor the following paid openings are score offers.
    guarded=A.copy();guarded[:,:2]*=1.0000001
    info['padding_only']=physical(out/'padding',guarded)
    info['diagnostics']={}
    for k in arms:
        strips=arms[k]
        for strip in strips:
            assert len(strip)==4
            x,y=np.array(strip[:-1]),np.array(strip[1:])
            assert max(abs(sat_pairs(A,A,x,y)))<1.e-6
            assert np.ptp(np.rad2deg(A[strip,2]))<1.63
        assert deg[k]==5
        blocked=death(k,.00375,.0025)
        # Any larger opening already costs more than S13, even with
        # independent ±.002 Cartesian jitter and ±.1 degree spins.
        _,H,_,_,_=build(k)
        left,right=40,332
        assert {left,right}.isdisjoint(drop(k))
        span=A[right,0]-A[left,0]+hv(A)[right]+hv(A)[left]
        assert abs(span-L)<1.e-10
        slope=H[right,0,6]-H[left,0,6]
        paid_floor=span+.0025*slope-2*.002-np.deg2rad(.1)-1e-10
        assert paid_floor>L+.002
        blocked.update(x_extremes=[left,right],x_slope=slope,larger_openings_floor=float(paid_floor))
        lower=death(k,0.,.01817 if k==250 else .08740)
        # One 7-variable opening in each matched arm, not a packing optimizer.
        v,P=basic(k)
        assert lower['max_opening_excluded']<v[-1]<lower['max_opening_excluded']+.000003
        item=physical(out/str(k),P)
        assert item['verification']['side']>L
        item.update(turn_degrees=float(-np.rad2deg(A[250,2])),
                    seated_degrees=float(np.rad2deg(P[k,2])),strips=strips,
                    shifts_and_opening=v.tolist(),partial_reseat_exclusion=blocked,
                    opening_lower=lower)
        info['diagnostics'][str(k)]=item
    info['status']='STOP: both full count, both wider; no n794 promotion'
    path=out/'receipt.json'
    path.write_text(json.dumps(info,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
    print(sha(path),round(process_time()-tick,3),'CPU seconds')
    print([(k,p['verification']['side']) for k,p in info['diagnostics'].items()])
    print([a['side_floor']for a in info['independent_width_screen']])
if __name__=='__main__':run(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

