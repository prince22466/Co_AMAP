"""n115: donor-free wall latched oblique material, axis free-space caps."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ..ultra_318.strike import V20,fold,verts,intra,sat_pairs,validate
from ..ultra_190_y.aperture import (Aperture,clique_cover,whole_core_cap,reconstruct)
from ..ultra_190_y.family_audit import marker_edges,capacity
from ..ultra_318.cut_bank import chord_matrix

WIDTHS=(10.99995,10.992)
N=115
PAD=4e-7
EPS=3e-7
HULLS=((5,7),(6,6),(6,7),(6,8),(7,7))
NOTCHES=((1,3,0),(2,3,1),(2,2,-1))
BEARINGS=(36.86989765,41.,45.)
OFFSET=((0.,0.),(.278,.195),(-.227,.183))
WALLS=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
BETA=(30.,-30.,40.,-40.,45.)
TAGS=('3x1','4x1','elbow','foot','wide')
AUX=18

def fcp(a):return np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
def axes(a):return fcp(a)
def half(d,a):return .5*np.sum(abs(np.asarray(d)@fcp(a).T),axis=-1)

def body(L,tag):
    hi,ni,ai,pi=tag
    m,n=HULLS[hi];depth,width,bias=NOTCHES[ni]
    words=[]
    j0=(n-width)//2+bias
    for i,j in itertools.product(range(m),range(n)):
        if i>=m-depth and j0<=j<j0+width:continue
        # The second bay is shallower and angularly staggered.
        if ni==2 and i==0 and 1<=j<3:continue
        words.append((i,j))
    theta=math.radians(BEARINGS[ai])
    p=np.c_[np.array(words)*(1+PAD)@fcp(theta),np.full(len(words),theta)]
    v=verts(p).reshape(-1,2)
    p[:,:2]+=.5*(L-v.max(axis=0)-v.min(axis=0))+np.array(OFFSET[pi])
    if np.min(verts(p))<PAD or np.max(verts(p))>L-PAD:return None
    return p,np.array(words)

def connector(index,deg):
    nam=TAGS[index]
    if nam=='3x1':pts=[(i,0) for i in range(3)]
    elif nam=='4x1':pts=[(i,0) for i in range(4)]
    elif nam=='elbow':pts=[(i,0) for i in range(4)]+[(0,1),(0,2)]
    elif nam=='foot':pts=[(i,0) for i in range(3)]+[(i,1) for i in range(2)]
    else:pts=[(i,j) for i in range(3) for j in range(2) if (i,j)!=(2,1)]
    theta=np.deg2rad(deg)
    return np.c_[np.array(pts)*(1+PAD)@fcp(theta),np.full(len(pts),theta)]

def standard(L):
    h=.5*(1+L/11)
    return (L-9*h)/2+h*np.arange(10)

def credit(P,tau,L):
    a=np.minimum(np.pi/4,fold(P[:,2])+tau)
    w=np.cos(a)+np.sin(a)
    d=np.sum((w-1)/(w+1))
    return float(d),int(np.floor(10*L+d+2e-7))

def audit_pair(A,B):
    i,j=np.array(list(itertools.product(range(len(A)),range(len(B)))),int).T
    return sat_pairs(A,B,i,j).reshape(len(A),len(B))

def normals(Q,R):
    A=Q[0,2];B=R[0,2]
    x=np.r_[axes(A),axes(B),-axes(A),-axes(B)]
    _,i=np.unique(x.round(10),axis=0,return_index=True)
    return x[np.sort(i)]

def latch_positions(L,P,words):
    vp=verts(P)
    for k,j in itertools.product(range(len(TAGS)),range(len(BETA))):
        R=connector(k,BETA[j]); vr=verts(R).reshape(-1,2)
        mi=vr.min(axis=0);ma=vr.max(axis=0)
        x=normals(P,R)
        for wi,w in enumerate(WALLS):
            # Candidate collection prioritizes exposed boundary tiles and
            # deep bay teeth, never whole row-phase changes.
            outside=vp@w
            max_o=outside.max(axis=1)
            lo=4 if len(P)<30 else 6
            select=set(np.argsort(-max_o)[:lo].tolist())
            select|=set(np.flatnonzero((words[:,0]>=words[:,0].max()-2)&
                         (abs(words[:,1]-.5*words[:,1].max())<=2)).tolist())
            ids=np.array(sorted(select))
            y=(L if np.sum(w)>0 else 0.)-np.max(vr@w)-PAD
            for ni,n in enumerate(x):
                # If both supports are parallel there is no unique latch
                # translation. That case is outside this fixed contact family.
                A=np.array([n,w]);det=np.linalg.det(A)
                if abs(det)<.16:continue
                B=vp[ids]@n
                rhs=B.max(axis=1)-np.min(vr@n)+PAD
                trans=np.c_[rhs,np.full(len(rhs),y)]@np.linalg.inv(A).T
                good=np.all(trans+mi>=PAD*.4,axis=1)&np.all(trans+ma<=L-PAD*.4,axis=1)
                z=trans[good];cids=ids[good]
                if not len(z):continue
                delta=z[:,None,None,:]+R[None,None,:,:2]-P[None,:,None,:2]
                D=np.max(abs(delta@x.T),axis=3)-.5*(1+abs(np.sin(P[0,2]-R[0,2]))+abs(np.cos(P[0,2]-R[0,2])))
                closest=np.min(D,axis=(1,2))
                contact=np.min(D[np.arange(len(z)),cids,:],axis=1)
                for ii in np.flatnonzero((closest>=2e-8)&(contact<=1.3e-5)):
                    t,i=z[ii],int(cids[ii])
                    Q=R.copy();Q[:,:2]+=t
                    yield Q,dict(shaped=k,bearing=BETA[j],wall=wi,normal=n.tolist(),contact_tile=i,
                                 translation=t.tolist(),minimum_core_gap=float(closest[ii]),actual_touch_gap=float(contact[ii]),
                                 contact_rhs=[float(B[ids.tolist().index(i)].max()-np.min(vr@n)+PAD),float(y)],
                                 cross_determinant=float(det))

def grid_lower(P,L):
    best=[]
    free=L-10-9*PAD
    for dx,dy in itertools.product((.08,.5,.92),repeat=2):
        x=.5+np.arange(10)*(1+PAD)
        Q=np.c_[np.array(list(itertools.product(x+dx*free,x+dy*free))),np.zeros(100)]
        g=audit_pair(P,Q).min(axis=0)
        Q=Q[g>3e-8]
        if len(Q)>len(best):best=Q
    return np.r_[P,best] if len(best) else P

def aperture_all(ov,P,L,summary):
    X=standard(L)
    records=[];out=None
    for s,tau in ((0.,0.),(.012,math.radians(.65))):
        ed,opts,num,area,sites=ov.overlay(P,L,s,tau,X,X,get_sites=s==0.)
        az,b=whole_core_cap(P,X,X,L,ed,s,tau)
        groups,nedge=clique_cover(opts)
        c0,b0=credit(P,tau,L)
        records.append(dict(shift=s,rotation=tau,free_area=area,axes_center_components=num,
            credit=c0,credit_cap=b0,apertures=int(ed.sum()),
            aperture_flow=len(P)+az,clique_cap=len(P)+len(groups),
            total_cap=min(b0,len(P)+az,len(P)+len(groups)),
            marker_options=opts.tolist(),cliques=groups,option_edges=nedge))
        if s==0.:
            A=reconstruct(P,sites,L);B=grid_lower(P,L)
            out=A if len(A)>=len(B) else B
    return records,out

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    ov=Aperture();rows=[]
    try:
        for L in WIDTHS:
            X=standard(L)
            records=[];seen=set();C_count=0;seen_count=0;inventory_drop=0
            rank={}
            for tag in itertools.product(range(len(HULLS)),range(len(NOTCHES)),range(len(BEARINGS)),range(len(OFFSET))):
                g=body(L,tag)
                if g is None:continue
                P,words=g
                C_count+=1
                if C_count%30==0:print("torso progress",L,C_count,seen_count,len(records),flush=True)
                px=chord_matrix(P,X,0).sum(axis=1);py=chord_matrix(P,X,1).sum(axis=1)
                pm=marker_edges(P,X,X,1.)
                for Q,d in latch_positions(L,P,words):
                    seen_count+=1
                    Z=np.r_[P,Q]
                    da,dc=credit(Z,0.,L)
                    if dc<N:inventory_drop+=1;continue
                    z=(tag,d['shaped'],d['bearing'],*np.round(d['translation'],8))
                    if z in seen:continue
                    seen.add(z)
                    sx=float(np.sum(np.floor(L-px-chord_matrix(Q,X,0).sum(axis=1)+3e-7)))
                    sy=float(np.sum(np.floor(L-py-chord_matrix(Q,X,1).sum(axis=1)+3e-7)))
                    pmq=int(np.sum(pm&marker_edges(Q,X,X,1.)))
                    coarse=len(Z)+int(min(sx,sy,pmq))
                    # Above-cutoff cases get the tighter joint row/column
                    # flow. Below the cutoff, the separate capacities
                    # already certify a shortage.
                    standard_cap=capacity(Z,X,X,L,1.) if coarse>=111 else None
                    r=dict(torso=list(tag),torso_count=len(P),connector_count=len(Q),tilted_core=len(Z),
                           tilt_over30=int(np.sum(fold(Z[:,2])>np.pi/6)),credit=da,credit_cap=dc,nominal_independent_cap=coarse,
                           nominal_flow_cap=standard_cap,total_cap=min(dc,coarse if standard_cap is None else standard_cap),**d)
                    # Preserve winners by actual tested cap, not by assuming
                    # unattached bays could be filled independently.
                    j=(tag[:3],d['shaped'],d['wall'])
                    if j not in rank or r['total_cap']>rank[j][0]['total_cap'] or (
                        r['total_cap']==rank[j][0]['total_cap'] and r['tilted_core']<rank[j][0]['tilted_core']):
                        rank[j]=(r,Z)
                    records.append(r)
            rank=sorted(rank.values(),key=lambda z:(-z[0]['total_cap'],z[0]['tilted_core'],z[0]['torso']))
            print('simple',L,C_count,seen_count,inventory_drop,len(records),
                  max((r['total_cap'] for r in records),default=None),sum(r['total_cap']>=N for r in records),flush=True)
            wins=[]
            for j,(r,Z) in enumerate(rank[:AUX]):
                ev,Q=aperture_all(ov,Z,L,r);r['tiers']=ev
                wins.append((len(Q),r,Q))
                print('refined',L,j,r['tilted_core'],r['total_cap'],ev[0]['total_cap'],ev[1]['total_cap'],len(Q),flush=True)
            W=None;pre=None
            if wins:
                k,r,Q=max(wins,key=lambda o:(o[0],-np.max(np.ptp(verts(o[2]).reshape(-1,2),axis=0))))
                W=validate(out,Q,k,L);pre=r
            rows.append(dict(L=L,torso_models=C_count,latch_geometries=seen_count,orientation_pruned=inventory_drop,
                  unique_inventory_pass=len(records),initial_max=max((r['total_cap'] for r in records),default=None),
                  initial_survivors=sum(r['total_cap']>=N for r in records),all_records=records,
                  refined=[r for r,z in rank[:AUX]],best_legal=W,best_source=pre))
            (out/'report.json').write_text(json.dumps(rows,indent=2)+'\n')
    finally:ov.close()
if __name__=='__main__':main()
