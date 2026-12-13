"""Interleaving modules: exact-shape relative apertures and shared translation cuts."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from autoresearch.common.geometry import groups
from ..ultra_190_y.aperture import Aperture,rectangle,ring
from ..ultra_115_mobile_aperture.mobile import common_polygon,clique
from ..ultra_115_mobile_aperture.outlier import append_boxes
from ..ultra_318.strike import V20,verts,hv,fold,intra,sat_pairs,validate
from ..ultra_58_crop.crop import BASE

LARGE=14.99995
E=4e-7
NB=40
SIG=np.array([[-1.,-1.],[-1.,1.],[1.,1.],[1.,-1.]])

def axes(a):
    return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])

def support(a):
    return abs(np.cos(a))+abs(np.sin(a))

def around(P,L):
    Q=P.copy();V=verts(Q).reshape(-1,2)
    Q[:,:2]-=.5*(V.max(axis=0)+V.min(axis=0))
    Q[:,:2]*=1+1.25e-7
    Q[:,:2]+=L/2
    return Q

def partitions(P,L):
    x,y=P[:,:2].T-L/2
    t=fold(P[:,2])>.12
    k=0
    for v,name in ((.48,'woven_a'),(-.65,'woven_b'),(.95,'woven_c')):
        for phase in (0.,.68):
            cutx=x>v*np.sin(.94*y+phase)
            cuty=y>v*np.sin(.87*x-phase)+.27
            G=cutx.astype(int)+2*cuty
            yield f'{name}_{k}',G
            yield f'{name}_tilt_{k}',G+4*t.astype(int)
            k+=1
    for v in (.38,.81):
        A=((x> -2.4+v*np.sin(y))+(x>2.65+v*np.cos(y)).astype(int)).astype(int)
        B=(y>.55*np.sin(.85*x))
        yield f'offset_bands_{v}',A+3*B.astype(int)
    angles=(.42,-.58,.88)
    for a in angles:
        xyz=(P[:,:2]-L/2)@axes(a).T
        u,v=xyz.T
        A=(u>-.73+.56*np.sin(v))
        B=(v>.38+.42*np.sin(u))
        yield f'oblique_grid_{a}',A.astype(int)+2*B.astype(int)
    # Nonrectangular material type regions separating axes and two tilted
    # lobes in the press-fit L-shaped region, not disconnected hull blocks.
    G=(x>.21*y)+(y>-.21*x).astype(int)*2
    G=np.where(t,4+(x+y>-.9).astype(int)+2*(x-y>2.4),G)
    yield 'L_tilt_lobes',G

def shifted_boxes(V,g,L,r,rotation_guard=None):
    n=int(g.max()+1)
    mn=np.array([V[g==i].reshape(-1,2).min(axis=0) for i in range(n)])
    mx=np.array([V[g==i].reshape(-1,2).max(axis=0) for i in range(n)])
    V0=V if rotation_guard is None else V+rotation_guard[:,None,None]
    V1=V if rotation_guard is None else V-rotation_guard[:,None,None]
    low=np.array([V0[g==i].reshape(-1,2).min(axis=0) for i in range(n)])
    high=np.array([V1[g==i].reshape(-1,2).max(axis=0) for i in range(n)])
    lo=np.maximum(-r,-low)-E
    hi=np.minimum(r,L-high)+E
    assert np.all(hi>=lo)
    inside=0
    for a,b in itertools.combinations(range(n),2):
        if np.all(np.maximum(mn[a],mn[b])<np.minimum(mx[a],mx[b])-E):inside+=1
    return lo,hi,inside

def union_polygons(ov,W,O):
    if not len(O):return [W]
    U=ov.poly(W);B=ov.decode('MULTIPOLYGON('+','.join('('+ring(x)+')' for x in O)+')')
    G=ov.union(ov.h,B);A=ov.difference(ov.h,U,G)
    assert A
    rr=[]
    try:
        for piece in ov.polygons(A):
            for q in ov.rings(piece):rr.append(np.asarray(q[:-1]))
    finally:
        for p in (A,G,B,U):ov.free(ov.h,p)
    return rr

def pair_cache(P,V,g,r,rotation_guard=None):
    B=V.mean(axis=1)
    s=1.-2*E if rotation_guard is None else np.maximum(0.,1.-2*E-2*rotation_guard)[:,None,None]
    Q=B[:,None,:]+(V-B[:,None,:])*s
    near=cKDTree(P[:,:2]).query_pairs(np.sqrt(2)*(1+2*r)+2*E,output_type='ndarray')
    source={}
    for i,j in near:
        a,b=g[i],g[j]
        if a==b:continue
        if rotation_guard is not None and max(rotation_guard[i],rotation_guard[j])>=.5-E:continue
        if a>b:a,b=b,a;i,j=j,i
        X=(Q[i,:,None,:]-Q[j,None,:,:]).reshape(-1,2)
        X=X[ConvexHull(X).vertices]
        source.setdefault((int(a),int(b)),[]).append((X,X.min(axis=0),X.max(axis=0)))
    return source

def one_pair(ov,lo,hi,polys):
    W=rectangle(*np.r_[lo,hi])
    X=[q for q,a,b in polys if np.all(a<=hi+E) and np.all(b>=lo-E)]
    if not len(X):
        return W,len(X),1
    C=union_polygons(ov,W,X)
    assert len(C)>0
    z=np.concatenate(C)
    # Include all feasible components, not just the one containing zero.
    q=z[ConvexHull(z).vertices]
    return q,len(X),len(C)

def coupled(ov,P,g,L,r,passes=2,rotation_guard=None):
    V=verts(P);m=int(g.max()+1)
    lo,hi,intersection_boxes=shifted_boxes(V,g,L,r,rotation_guard)
    initial=(lo.copy(),hi.copy())
    cached=pair_cache(P,V,g,r,rotation_guard)
    A=[];rhs=[];rows=[]
    for step in range(passes):
        stats=[]
        for (i,j),O in cached.items():
            a=lo[j]-hi[i];b=hi[j]-lo[i]
            if np.any(b-a<2*E):
                a-=E;b+=E
            Q,n,comp=one_pair(ov,a,b,O)
            U=np.roll(Q,-1,axis=0)-Q
            norm=np.linalg.norm(U,axis=1)
            u=U[norm>1e-8];v=np.c_[u[:,1],-u[:,0]]/np.linalg.norm(u,axis=1)[:,None]
            # Use computed support maxima regardless of polygon winding.
            C=np.r_[v,[[1,0],[-1,0],[0,1],[0,-1]]]
            M=np.zeros((len(C),2*m));M[:,2*i:2*i+2]=-C;M[:,2*j:2*j+2]=C
            h=np.max(Q@C.T,axis=0)+4*E
            A.extend(M);rhs.extend(h)
            stats.append(dict(labels=[i,j],obstacles=n,region_rings=comp,
                              span=(Q.max(axis=0)-Q.min(axis=0)).tolist()))
        Ab=np.array(A).reshape(-1,2*m);bb=np.array(rhs)
        Z=np.r_[lo.reshape(1,-1),hi.reshape(1,-1)].T
        end=[]
        for k in range(2*m):
            c=np.zeros(2*m);c[k]=1.
            z0=linprog(c,A_ub=Ab,b_ub=bb,bounds=Z,method='highs')
            z1=linprog(-c,A_ub=Ab,b_ub=bb,bounds=Z,method='highs')
            if not(z0.success and z1.success):raise RuntimeError((k,z0,z1))
            end.append((z0.x[k]-E,z1.x[k]+E))
        end=np.array(end)
        lo=np.maximum(lo,end[:,0].reshape(-1,2));hi=np.minimum(hi,end[:,1].reshape(-1,2))
        rows.append(dict(iteration=step,relative=stats,cuts=len(A),max_motion=float(np.max(np.maximum(abs(lo),abs(hi))))))
    return lo,hi,Ab,bb,dict(module_boxes_interleaving=intersection_boxes,iterations=rows,
               nominal_motion=float(np.max(np.maximum(abs(initial[0]),abs(initial[1])))))

def footprints(P,g,lo,hi,rotation_guard=None):
    c=(lo+hi)*.5;R=(hi-lo)*.5
    rows=[]
    for i,(k,p) in enumerate(zip(g,P)):
        A=axes(p[2])
        h=.5-np.abs(A)@R[k]-2*E
        if rotation_guard is not None:h-=rotation_guard[i]
        if np.min(h)<=0:continue
        rows.append(p[:2]+c[k]+(SIG*h)@A)
    return np.asarray(rows).reshape(-1,4,2)

def reentry(ov,P,g,L,lo,hi,rotation_guard=None):
    V=footprints(P,g,lo,hi,rotation_guard)
    assert len(V)>0
    bound=[];radii=[]
    for i in range(NB):
        a,b=np.pi/2*np.array([i,i+1])/NB;z=.5*(a+b)
        s=.5*min(float(support(a)),float(support(b)))-E
        C=common_polygon(z,.5*(b-a),np.zeros(2),steps=3)
        O=(V[:,:,None,:]+C[None,None,:,:]).reshape(len(V),-1,2)
        W=rectangle(s,s,L-s,L-s)
        obs=[v[ConvexHull(v).vertices] for v in O]
        U=ov.poly(W);B=ov.decode('MULTIPOLYGON('+','.join('('+ring(x)+')' for x in obs)+')')
        G=ov.union(ov.h,B);A=ov.difference(ov.h,U,G)
        assert A
        start=len(bound)
        try:append_boxes(bound,i,ov,A)
        finally:
            for p in (A,G,B,U):ov.free(ov.h,p)
        radii.append(len(bound)-start)
    X=np.asarray(bound,dtype=float).reshape(-1,5)
    C,edges=clique(X,NB)
    return len(C),X,dict(obstacles=len(V),options=len(X),clique=C,edges=edges,
                          selected_bearing_bins=int(np.count_nonzero(radii)))

def feasible_placement(P,g,L,lo,hi,A,b,theta,window=None,time_limit=1.5):
    # Full SAT disjunctions, with shared group shifts and a free entrant
    # center. Only a verified whole square is a positive result.
    m=len(lo);ne=2*(m+1);h=.5*support(theta)+E
    W=verts(P)
    wm=np.array([W[g==i].reshape(-1,2).min(axis=0) for i in range(m)])
    wx=np.array([W[g==i].reshape(-1,2).max(axis=0) for i in range(m)])
    cl=np.r_[np.maximum(lo,-wm+E).ravel(),h,h]
    ch=np.r_[np.minimum(hi,L-wx-E).ravel(),L-h,L-h]
    if window is not None:
        cl[-2:]=np.maximum(cl[-2:],window[:2]-E)
        ch[-2:]=np.minimum(ch[-2:],window[2:]+E)
    if np.any(ch<cl):return None,'wall'
    pp=np.r_[P,[[0.,0.,theta]]];g0=np.r_[g,m]
    rows=[];rhs=[];integer=0
    for k,l in zip(A,b):
        ix=np.flatnonzero(abs(k)>1e-14)
        rows.append((ix.tolist(),k[ix].tolist()));rhs.append(l)
    for i,j in itertools.combinations(range(len(pp)),2):
        u,v=g0[i],g0[j]
        if u==v:continue
        a,bt=pp[i,2],pp[j,2];d=pp[j,:2]-pp[i,:2]
        l=cl[2*v:2*v+2]-ch[2*u:2*u+2]+d
        h=ch[2*v:2*v+2]-cl[2*u:2*u+2]+d
        if np.linalg.norm(np.maximum(np.maximum(l,-h),0.))>1.415:continue
        Y=np.r_[axes(a),axes(bt),-axes(a),-axes(bt)]
        nh=.5*(1+support(a-bt))+2*E
        Y=np.unique(Y.round(10),axis=0)
        maxp=np.maximum(Y*l[None,:],Y*h[None,:]).sum(axis=1)
        minp=np.minimum(Y*l[None,:],Y*h[None,:]).sum(axis=1)
        if np.max(minp)>=nh:continue
        use=maxp>=nh
        if not np.any(use):return None,'pair_domain_empty'
        S=Y[use];T=nh-S@d;BB=nh-minp[use]+6*E
        I=[2*u,2*u+1,2*v,2*v+1]
        if len(S)==1:
            t=S[0];rows.append((I,[t[0],t[1],-t[0],-t[1]]));rhs.append(-T[0])
        else:
            js=[]
            for n0 in range(len(S)):
                t=S[n0];q=ne+integer;integer+=1;js.append(q)
                rows.append((I+[q],[t[0],t[1],-t[0],-t[1],BB[n0]]))
                rhs.append(BB[n0]-T[n0])
            rows.append((js,[-1.]*len(js)));rhs.append(-1.)
    i=[];j=[];x=[]
    for k,(keys,data) in enumerate(rows):
        i.extend([k]*len(keys));j.extend(keys);x.extend(data)
    M=coo_array((x,(i,j)),shape=(len(rows),ne+integer)).tocsc()
    Z=milp(np.zeros(ne+integer),integrality=np.r_[np.zeros(ne),np.ones(integer)],
           bounds=Bounds(np.r_[cl,np.zeros(integer)],np.r_[ch,np.ones(integer)]),
           constraints=LinearConstraint(M,-np.inf,rhs),options=dict(time_limit=time_limit))
    if Z.x is None:return None,str(Z.message)
    Q=pp.copy();Q[:,:2]+=Z.x[:ne].reshape(-1,2)[g0]
    if intra(Q)<2e-8:return None,'guard_rejected'
    V=verts(Q)
    if np.min(V)<0 or np.max(V)>L:return None,'wall_rejected'
    return Q,'true_unit_pass'

def control(out,ov):
    L=3.46
    R=np.array([[.72+i*1.01,.72+j*1.01,0.] for i in range(3) for j in range(3) if (i,j)!=(1,1)])
    labels=np.array([0 if i==0 or (i,j)==(1,2) else 1 for i in range(3) for j in range(3) if (i,j)!=(1,1)])
    W=R.copy();W[:,1]+=np.where(labels==0,-.15,.15)
    assert intra(W)>2e-8
    frozen,_,_=reentry(ov,W,labels,L,np.zeros((2,2)),np.zeros((2,2)))
    lo,hi,A,b,x=coupled(ov,W,labels,L,.28,passes=2)
    extra,B,f=reentry(ov,W,labels,L,lo,hi)
    assert extra>=1 and x['module_boxes_interleaving']>0
    Q,m=feasible_placement(W,labels,L,lo,hi,A,b,0.,time_limit=3.)
    assert Q is not None,(m,f,lo,hi)
    y=validate(out,Q,len(Q),L)
    return dict(frozen_capacity=frozen,lo=lo.tolist(),hi=hi.tolist(),interleaving=x,
                arbitrary_bearing_cap=extra,milp=m,witness=y)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--donor',type=int,default=211);a.add_argument('--width',type=float,default=LARGE)
    args=a.parse_args();out=args.out;W=args.width;out.mkdir(exist_ok=True,parents=True)
    b=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    P=around(np.asarray(dict(groups(b))[args.donor],float),W)
    ov=Aperture()
    try:
        z=out/'owned_control';z.mkdir(exist_ok=True)
        R=dict(baseline=BASE,official=V20,n=args.donor,width=W,control=control(out,ov),
               own=validate(z,P,len(P),W),records=[])
        for name,g in partitions(P,W):
            _,g=np.unique(g,return_inverse=True)
            g=np.asarray(g,dtype=int);m=int(g.max()+1)
            if min(np.bincount(g))<3:continue
            for r in (.25,.50):
                lo,hi,A,b,x=coupled(ov,P,g,W,r)
                cap,B,y=reentry(ov,P,g,W,lo,hi)
                row=dict(geometry=name,labels=g.tolist(),radius=r,lo=lo.tolist(),hi=hi.tolist(),
                         cap=cap,aperture=y,coupled=x,remaining=A.shape[0],threshold=0,
                         independent_geometry=B.tolist())
                if cap:
                    candidates=sorted(B,key=lambda s:-(s[3]-s[1])*(s[4]-s[2]))[:4]
                    for i,B0 in enumerate(candidates):
                        t=(B0[0]+.5)*np.pi/(2*NB)
                        Q,msg=feasible_placement(P,g,W,lo,hi,A,b,t,window=B0[1:])
                        row.setdefault('attempts',[]).append(dict(theta=float(t),box=B0[1:].tolist(),result=msg))
                        if Q is not None:
                            w=out/f'candidate_{name}_{r:.2f}';w.mkdir(exist_ok=True)
                            row['witness']=validate(w,Q,len(Q),W);break
                R['records'].append(row)
                (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
                print(name,r,cap,x['iterations'][-1]['max_motion'],row.get('attempts'),flush=True)
                if 'witness' in row:return
    finally:ov.close()

if __name__=='__main__':main()
