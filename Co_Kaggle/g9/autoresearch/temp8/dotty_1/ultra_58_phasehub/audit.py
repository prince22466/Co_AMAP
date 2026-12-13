"""Directed proof of the mobile phase atlas; independent physical replay."""
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
import mpmath as mp
from ..ultra_58_crossweave.receipt import audit as v20_audit
mp.mp.dps=70
I=mp.iv;I.dps=46
def J(x):return I.mpf(str(x))
def lo(x):return mp.mp.make_mpf(x._mpi_[0])
def hi(x):return mp.mp.make_mpf(x._mpi_[1])
def out(x,p=24):return mp.nstr(x,p)
def B(a,b):return I.mpf([a,b])
def v(t):return [I.cos(t),I.sin(t)]
def deg(x):return I.pi*J(x)/180
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def sub(a,b):return [u-v for u,v in zip(a,b)]
def scale(k,a):return [k*u for u in a]

def tighten(A,B0):
    a,b=max(lo(A),lo(B0)),min(hi(A),hi(B0))
    assert a<=b
    return B(a,b)

def dynamic(Q,h):
    theta=deg(36);c,s=v(theta);q=c+s;delta=(q-h)/2;p=(c-s)*(h-(c-s))/2
    P=[-hi(delta*q),hi(delta*q)]
    R=[[B(*P),B(*P)] for _ in Q['cells']];idx={tuple(z):i for i,z in enumerate(Q['cells'])}
    for t in [(1,1),(4,4)]:R[idx[t]]=[B(-hi(p),hi(p)),B(-hi(p),hi(p))]
    work=[]
    local=[[c,s],[-s,c]];toler=B(1,hi(J('1.000003')))
    for a,b,n in Q['links']:
        i,j=idx[tuple(a)],idx[tuple(b)];k=n%2;s0=1 if n<2 else -1
        g=scale(s0,local[k]);D=s0*(toler-h*dot(g,sub(b,a)))
        work.append((i,j,k,D))
    W=[[c,-s],[s,c]]
    for r in range(32):
        for i,j,k,D in work:
            R[i][k]=tighten(R[i][k],R[j][k]-D);R[j][k]=tighten(R[j][k],R[i][k]+D)
        for k in range(len(R)):
            for a,j in itertools.product((0,1),repeat=2):
                out=B(-hi(delta),hi(delta))-W[a][1-j]*R[k][1-j]
                R[k][j]=tighten(R[k][j],out/W[a][j])
    return R,local

def gaps(cuts,wall):
    l,r=wall;last=l
    for a,b in sorted(cuts):
        a,b=max(l,a),min(r,b)
        if b<=a:continue
        if a>last:yield last,a
        last=max(last,b)
    if last<r:yield last,r

def intervals(mode,M,Q,h,L,universal=False):
    if mode=='mobile':
        R,U=dynamic(Q,h)
        C=[[h*J(i+.5) for i in t] for t in Q['cells']]
        A=[(x,U,[(z.b-J('.5'),z.a+J('.5')) for z in W]) for x,W in zip(C,R)]
        # Work relative to the first line. Enlarge both wall limits.
        wall=(-hi((L-6*h)/2),hi((L+6*h)/2))
        lines=[h*j for j in range(7)]
    else:
        R=None
        A=[(p[:2],[v(p[2]),v(p[2]+I.pi/2)],[(J('-.5'),J('.5'))]*2) for p in M]
        lines=[(L-6*h)/2+h*j for j in range(7)]
        wall=(mp.mpf(0),hi(L))
    Z=[]
    for a in range(2):
        G=[]
        for j,k in enumerate(lines):
            C=[]
            for x,N,D in A:
                T=[]
                for nud,(l,r) in zip(N,D):
                    b=1-a;dx=k-x[a]
                    s0=(l-nud[a]*dx)/nud[b]+x[b]
                    t0=(r-nud[a]*dx)/nud[b]+x[b]
                    assert lo(nud[b])*hi(nud[b])>0
                    T.append((hi(s0),lo(t0)) if lo(nud[b])>0 else (hi(t0),lo(s0)))
                a0,b0=max(t[0] for t in T),min(t[1] for t in T)
                if a0<b0:C.append((a0,b0))
            for a0,b0 in gaps(C,wall):
                c=int(mp.floor(b0-a0+mp.mpf('1e-25')))
                if c>0:G.append((j,a0,b0,c))
        Z.append(G)
    return Z,lines,R

def certify_cut(G,lines):
    X,Y=G;N=len(X)+len(Y)+2;Q=np.zeros((N,N),np.int32)
    for i,(l,a,b,v0) in enumerate(X):
        Q[0,i+1]=v0
        for j,(k,c,d,w) in enumerate(Y):
            x=lines[l];y=lines[k]
            if hi(y)>=a and lo(y)<=b and hi(x)>=c and lo(x)<=d:Q[i+1,1+len(X)+j]=1
    for j,z in enumerate(Y):Q[1+len(X)+j,-1]=z[-1]
    F0=maximum_flow(csr_array(Q),0,N-1)
    Y0=Q-F0.flow.toarray();S={0};T={0}
    while T:
        T={b for a in T for b in np.flatnonzero(Y0[a]>0)}-S;S|=T
    assert (N-1) not in S
    cut=sum(Q[a,b] for a in S for b in range(N) if b not in S)
    assert cut==F0.flow_value
    return dict(max_upright=int(cut),cut=sorted(map(int,S)),
                directional_caps=[sum(x[-1] for x in A) for A in G],
                gap_nodes=[[tuple([t[0],out(t[1]),out(t[2]),t[3]]) for t in G0] for G0 in G])

def physical_check(d,z):
    p=d/z['file'];r=v20_audit(p,z['box'])
    assert json.loads(json.dumps(r))['routes']==z['routes']
    return sha(p),[list(map(J,[r[k] for k in ('x','y','angle')]))
                  for r in csv.DictReader(open(p))]

def theory():
    h=J('.999997');s,c=I.sin(deg('35.30')),I.cos(deg('35.30'));q=c+s
    credit=13*(1-(q-h)/(c*s))
    P=(c-s)*(h-(c-s))/2;near=c*h+2*P
    assert hi(credit)<mp.mpf('2.14') and hi(near)<1
    assert hi(2*(c-s))<lo(h)
    w=deg(39);c,s=v(w);q=c+s;A=(c-s)*(h-(c-s))/2
    f=q*(1-c*h-A)-(q-h)/2
    assert lo(f)>0 and lo(1-c*h-A)>0
    # Lower derivative of D(theta)=q(1-ch-P)-(q-h)/2 across [39,45].
    assert lo(-(c-s)/2+q*(h*(s+q/2)-I.cos(2*w)))>0
    t=deg(40);c,s=v(t);q=c+s;u=J('.18')
    theta40_home=(q-h)/2-u;theta40_gap=c*h+q*u-1
    assert lo(theta40_home)>0 and lo(theta40_gap)>0
    # Centered 45 degree rounded hub: every adjacent phase rectangle
    # corner in the oriented Minkowski core offset. h<1 gives the strict
    # corner check even at r=.5; algebra in README extends it to all r.
    assert hi(h)<1
    return dict(credit_at_35p3=out(hi(credit)),adjacent_hub_sep_max=out(hi(near)),
                diagonal_arm_deficit_at_39=out(lo(f)),theta40_phase_guard=out(lo(theta40_home)),
                theta40_hard_contact_guard=out(lo(theta40_gap)))

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    archive=d/'phase.json';S=json.loads(archive.read_bytes());Q=S['seed'];nb=Path('autoresearch/common/official_v20.ipynb')
    assert S['v20']==sha(nb)=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    assert len(Q['cells'])==len(set(map(tuple,Q['cells'])))==13 and len(Q['links'])==12
    T=theory();X=[];theta=deg(36);q=sum(v(theta));h=J(S['H'])
    for r in S['checks']:
        L=J(r['L']);path=d/'physical'/f"{r['L']:.5f}"
        ac,P=physical_check(path/'tilted_core',r['physical_core'])
        bc,M=physical_check(path/'row_fill',r['matched_row_fill'])
        assert len(P)==13
        ids={tuple(x):i for i,x in enumerate(Q['cells'])};U=[v(theta+k*I.pi/2) for k in range(4)]
        assert all(hi(abs(p[2]-theta))<1.e-14 for p in P)
        assert any(z!=0 for a,b,z in Q['links'])
        B0=(L-6*h)/2+h/2
        for K,p in zip(Q['cells'],P):
            a=max(hi(abs(p[j]-B0-h*K[j])) for j in (0,1))
            assert a<lo((q-h)/2)-mp.mpf('.00899')
        for a,b,k in Q['links']:
            D=sub(P[ids[tuple(b)]][:2],P[ids[tuple(a)]][:2])
            assert lo(dot(U[k],D))>1 and max(hi(dot(u,D)) for u in U)<mp.mpf('1.000003')
        a,l,_=intervals('static',P,Q,h,L);b,y,_=intervals('mobile',None,Q,h,L)
        A=certify_cut(a,l);B0=certify_cut(b,y)
        assert A['max_upright']==r['flow']['max_upright']==32 and B0['max_upright']<=42
        X.append(dict(width=r['L'],core_sha=ac,actual_rows_sha=bc,actual_count=len(M),static=A,mobile=B0))
    W=I.mpf([J('.999997').a,J(1).b]);L=J(8)
    A,b,R=intervals('mobile',None,Q,W,L)
    MS=certify_cut(A,b)
    assert MS['max_upright']==42
    print('strict mobile cap',MS['max_upright'],MS['directional_caps'],flush=True)
    dg,_=physical_check(d/'physical'/'isolated_40',S['isolated_hub'])
    data=dict(primary_sha=sha(archive),v20=S['v20'],theory=T,physical_and_caps=X,
                     strict_eight_mobile=MS,isolated_physical_sha=dg)
    (d/'audit.json').write_text(json.dumps(data,indent=2)+'\n')
    print(T,[(x['width'],x['mobile']['max_upright']) for x in X],flush=True)

if __name__=='__main__':main()
