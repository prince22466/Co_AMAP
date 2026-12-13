"""Finite two-contact join diagnostic from owned n178, no whole-packing fit."""
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from ..ultra_318.strike import V20,fold
from ..ultra_58_crop.crop import BASE
HBOX=6.9233335965
RGRID=RC=.15
GUARD=1.e-8
TOUCH=1.e-6
RROUND=.0682353511
LOCAL=[(69,78,81,65,68,1),(158,167,170,154,157,-1)]
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load():
    with open('submission_13.csv') as f:
        h=next(f);R=[x for x in f if x.split(',',2)[1]=='178']
    R=sorted(csv.DictReader([h,*R]),key=lambda x:int(x['square_id']))
    assert len(R)==178 and [int(r['square_id']) for r in R]==list(range(178))
    return np.array([[float(r[x]) for x in ('x','y','angle')] for r in R])
def vec(t):return np.array([math.cos(t),math.sin(t)])
def axes(a,b):return np.array([vec(t+q*math.pi/2) for t in (a,b) for q in range(4)])
def support(a,b):return .5*(1+abs(math.cos(a-b))+abs(math.sin(a-b)))
def sat(P,i,j):
    a,b=P[[i,j],2];n=axes(a,b);v=n@(P[j,:2]-P[i,:2])-support(a,b)
    k=v.argmax();return v[k],int(k)
def comps(P):
    K=set(np.flatnonzero(fold(P[:,2])>.01).tolist());S=[]
    while K:
        L={min(K)};Q=set()
        while L:Q|=L;L={v for u in L for v in K if sat(P,u,v)[0]<1.e-6}-Q
        K-=Q;S.append(sorted(Q))
    return S
def follow(P,i,a,s):
    j=i;Q=[i]
    while True:
        t=P[j,:2].copy();t[a]+=s
        d=np.linalg.norm(P[:,:2]-t,axis=1);k=int(np.argmin(d))
        if d[k]>1e-8 or fold(P[k,2])>1e-8:break
        j=k;Q.append(j)
    assert abs(s*P[j,a]+.5-HBOX)<GUARD
    return Q

def branch_case(P,L,degrees,m,grid_degrees=0):
    c,i,j,N,W,s=L;A,B,Bn,Bw=s*(P[[i,j,N,W],:2]-P[c,:2]);beta=P[i,2]
    theta=math.radians(degrees);g0=math.radians(grid_degrees);G=axes(theta,beta);h=support(theta,beta)
    Z=[]
    paths={(a,b):follow(P,b,a,s*(-1 if a==0 else 1)) for a,b in itertools.product(range(2),(N,W))}
    for a,b in itertools.product(range(8),repeat=2):
        u,v=G[[a,b]];M=np.array([u,v])
        rhs=[u@A-h,v@B-h];J=np.linalg.det(M);gu=np.abs(u).sum();gv=np.abs(v).sum()
        if abs(J)<1e-10:
            align=1 if u@v>0 else -1
            q=abs(rhs[1]-align*rhs[0])-(RC*np.abs(v-align*u).sum()+m*(gu+gv)+2*TOUCH)
            assert q>GUARD
            k=['parallel',q]
        else:
            V=np.linalg.inv(M);c0=V@rhs
            e=abs(V)@(m*np.array([gu,gv])+TOUCH)
            C0=max(abs(c0)-e)
            if C0>RC+GUARD:k=['center_tube',float(C0-RC)]
            else:
                q0=[];T=G@V
                for D,w in [(A,0),(B,1)]:
                    a0=G-(T[:,w,None]*[u,v][w])
                    x=m*(np.abs(a0).sum(axis=1)+np.abs(T[:,1-w])*[gu,gv][1-w])+TOUCH*np.abs(T).sum(axis=1)
                    q0.append(float((G@(D-c0)-h-x-TOUCH).max()))
                bnd=[]
                if max(q0)>GUARD:k=['would_be_separate',max(q0)]
                else:
                    for side,D in [(N,Bn),(W,Bw)]:
                        padx=GUARD+(len(paths[0,side])-1)*2*RGRID*math.sin(g0)
                        pady=GUARD+(len(paths[1,side])-1)*2*RGRID*math.sin(g0)
                        lo=np.array([-padx,-RGRID]);hi=np.array([RGRID,pady])
                        R=axes(theta,0)
                        h0=max(1,support(theta,0)-math.sqrt(2)*g0/2)
                        T=R@V;e=np.abs(T)@(m*np.array([gu,gv])+TOUCH)
                        p=(R@(D-c0))+e+np.maximum(R*lo,R*hi).sum(axis=1)
                        p[4:]+=math.sin(g0)*(np.linalg.norm(D,np.inf)+RGRID+RC)*2
                        bnd.append(h0-float(p.max()))
                    if max(bnd)>GUARD:k=['wall_cut',max(bnd)]
                    else:k=['unresolved',0.]
        Z.append({'pair':[a,b],'proof':k[0],'guard':float(k[1])})
    return dict(angle=degrees,mate_radius=m,grid_angle_tolerance=grid_degrees,branches=Z,
                closed=not any(z['proof']=='unresolved' for z in Z))

def local_witness(P,L,degrees):
    c,i,j,N,W,s=L;A,B,H,V=s*(P[[i,j,N,W],:2]-P[c,:2]);t=math.radians(degrees)
    a=P[i,2];R=axes(t,a);h=support(t,a);Q=axes(t,0.);candidates=[]
    for p,q in itertools.product(range(8),repeat=2):
        M=R[[p,q]]
        if abs(np.linalg.det(M))<1e-8:continue
        X=np.linalg.solve(M,[R[p]@A-h,R[q]@B-h])
        if max(abs(X))>RC or abs((R@(A-X)-h).max())>GUARD or abs((R@(B-X)-h).max())>GUARD:continue
        moves=[]
        for D in (H,V):
            slack=support(t,0)-Q@(D-X)
            z=slack.argmin();h0=max(0.,slack[z])
            moves.append(dict(normal=int(z),lower_movement=float(h0), vector=(h0*Q[z]).tolist()))
        candidates.append(dict(axes=[p,q],center=X.tolist(),blockers=moves))
    return candidates

def soft_inclusion(P,L,degrees,branch):
    c,i,j,N,W,s=L;A,B=(s*(P[[N,W],:2]-P[c,:2]));t=math.radians(degrees)
    X=np.asarray(branch['center']);Z=[]
    f=1-2*RROUND
    V=np.array(list(itertools.product([-.5,.5],repeat=2)))
    T=np.array([vec(t),vec(t+math.pi/2)])
    core=np.asarray([f*(a@T+b) for a,b in itertools.product(V,V)])
    hull=ConvexHull(core).vertices
    for i,B0 in [(N,A),(W,B)]:
        cert=[]
        for p,q in itertools.product([-GUARD,RGRID],[-RGRID,GUARD]):
            d=B0-X+[p,q];M=[]
            for a,b in zip(hull,np.roll(hull,-1)):
                e=core[b]-core[a]
                u=float(np.clip((d-core[a])@e/(e@e),0,1))
                M.append((np.linalg.norm(d-core[a]-u*e),int(a),int(b),u))
            v,i0,j0,t0=min(M)
            if v<2*RROUND-GUARD:cert.append([p,q,i0,j0,t0,float(2*RROUND-v)])
            else:cert.append(None)
        Z.append(dict(blocker=i,cert=cert,entire_box_excluded=all(x is not None for x in cert)))
    return Z

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('folder',type=Path);d=q.parse_args().folder
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    P=load()
    U=[]
    for L0 in LOCAL:
        c,i,j,N,W,s=L0
        outer={}
        for a,b in itertools.product(range(2),(N,W)):
            z=s*(-1 if a==0 else 1);p=follow(P,b,a,z);outer[f'{a}:{b}']=[z,p]
        A={};S={}
        for theta in [-5,5]:
            Z=local_witness(P,L0,theta);assert len(Z)==1
            A[theta]=Z[0];S[theta]=soft_inclusion(P,L0,theta,Z[0])
        B=[branch_case(P,L0,th,m,t) for th,m,t in itertools.product([-5,5],[0,.01,.02,.025,.030,.04],[0,.2])]
        print(c, [(t,A[t]['center'],[x['lower_movement'] for x in A[t]['blockers']], [z['entire_box_excluded'] for z in S[t]]) for t in (-5,5)],flush=True)
        print([(z['angle'],z['mate_radius'],z['grid_angle_tolerance'],z['closed']) for z in B],flush=True)
        U.append(dict(labels=L0,wall_paths=outer,hard_link=A,soft_at_hard_link=S,guarded_branches=B))
    C=comps(P);assert list(map(len,C))==[8,16,8]
    D=[]
    for i,j in itertools.combinations(range(3),2):
        T=sorted((sat(P,a,b)[0],a,b) for a,b in itertools.product(C[i],C[j]))
        D.append(dict(cut=[i,j],closest=list(T[0]),within_m04_t5=[list(x) for x in T if x[0]<.08+2*(support(math.radians(5),0)-1)+TOUCH]))
    O=dict(baseline_sha=BASE,v20=V20,container_half=HBOX,guard=GUARD,contact_tolerance=TOUCH,local_grid_bound=RGRID,connector_bound=RC,
           rounded_r=RROUND,tilted_components=C,local=U,direct=D)
    (d/'join.json').write_text(json.dumps(O,indent=2)+'\n')

if __name__=='__main__':main()
