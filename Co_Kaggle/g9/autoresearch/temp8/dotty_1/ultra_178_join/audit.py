"""Directed audit of n178's two-contact junction and wall-connected blockers."""
import argparse,csv,hashlib,itertools,json,math,io
import pandas as pd
from pathlib import Path
import mpmath as mp
from autoresearch.common.score_official import verify
mp.mp.dps=70
I=mp.iv;I.dps=53
def J(x):return I.mpf(str(x))
def lo(x):return mp.mp.make_mpf(x._mpi_[0])
def hi(x):return mp.mp.make_mpf(x._mpi_[1])
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def out(x,p=24):return mp.nstr(x,p)
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def add(a,b):return [u+v for u,v in zip(a,b)]
def sub(a,b):return [u-v for u,v in zip(a,b)]
def mul(k,a):return [k*u for u in a]
def one(a):return sum(abs(x) for x in a)
def deg(x):return I.pi*J(x)/180
def nvec(a):return [I.cos(a),I.sin(a)]
def faces(a,b):return [nvec(t+q*I.pi/2) for t in (a,b) for q in range(4)]
def h0(a,b):return (1+abs(I.cos(a-b))+abs(I.sin(a-b)))/2
def support_box(n,l,h):return sum(max(hi(a*b),hi(a*c)) for a,b,c in zip(n,l,h))
def det(a,b):return a[0]*b[1]-a[1]*b[0]
def vec_inv(u,v):
    D=det(u,v)
    return [[v[1]/D,-u[1]/D],[-v[0]/D,u[0]/D]]
def transpose(W):return list(zip(*W))

def src(P,i,j):
    n=faces(P[i][2],P[j][2]);p=sub(P[j][:2],P[i][:2]);h=h0(P[i][2],P[j][2])
    return max(lo(dot(v,p)-h) for v in n),max(hi(dot(v,p)-h) for v in n)

def comps(P,E,Z):
    rem=set(E);G=[]
    while rem:
        T={min(rem)};S=set()
        while T:
            S|=T;T={v for u in T for v in rem if u!=v and Z[tuple(sorted((u,v)))][1]<mp.mpf('1e-6')}-S
        rem-=S;G.append(sorted(S))
    return G

def branch(n,G,h,P,O,wall,paths,s,th,w,gd,rel,eta):
    a,b=w['pair'];u,v=G[a],G[b];A,B,N,W=P
    gu,gv=one(u),one(v);rst=[dot(u,A)-h,dot(v,B)-h]
    ja,jb=(1 if (a%4-b%4)%4==0 else -1),((a//4==b//4) and (a%2==b%2))
    why=w['proof'];g=J(O['guard']);tol=J(O['contact_tolerance'])
    grid=J(O['local_grid_bound']);center=J(O['connector_bound'])
    if jb:
        Q=abs(rst[1]-ja*rst[0])-center*one(sub(v,mul(ja,u)))-rel*(gu+gv)-2*tol
        assert why=='parallel' and lo(Q)>hi(g),(a,b,why,Q)
        return lo(Q)
    M=vec_inv(u,v);c=[dot(a0,rst) for a0 in M]
    eta0=[rel*gu+tol,rel*gv+tol]
    if why=='center_tube':
        q=max(lo(abs(z)-dot(list(map(abs,p)),eta0)-center) for z,p in zip(c,M))
    elif why=='would_be_separate':
        Q=[]
        for D0,p in [(A,0),(B,1)]:
            for n0 in G:
                k=[dot(n0,x) for x in transpose(M)]
                C=sub(n0,mul(k[p],[u,v][p]))
                err=rel*(one(C)+abs(k[1-p])*[gu,gv][1-p])+tol*one(k)
                Q.append(lo(dot(n0,sub(D0,c))-h-err-tol))
        q=max(Q)
    elif why=='wall_cut':
        Q=[]
        for i,E in [(n[3],N),(n[4],W)]:
            b0,b1=[g+(len(paths[f'{a0}:{i}'][1])-1)*2*grid*I.sin(gd) for a0 in (0,1)]
            supp=h0(th,J(0))-I.sqrt(2)*gd/2
            hlow=max(mp.mpf(1),lo(supp))
            K=faces(th,J(0));V=[]
            for j0,v0 in enumerate(K):
                r=[dot(v0,x) for x in transpose(M)]
                w0=hi(dot(v0,sub(E,c))+dot(list(map(abs,r)),eta0))
                w0+=support_box(v0,[-b0,-grid],[grid,b1])
                if j0>=4:
                    w0+=hi(2*I.sin(gd)*(J(max(hi(abs(x)) for x in E))+grid+center))
                V.append(w0)
            Q.append(hlow-max(V))
        q=max(Q)
    else:
        assert why=='unresolved'
        return None
    assert q>hi(g),(a,b,why,q)
    return q

def exact_local(P,th,G,h,O,Q):
    # Reconstruct the *exact* finite-contact solution, not its stored
    # floating approximation; SAT equality on selected faces by construction.
    A,B,N,W=P;sel=Q['axes'];u,v=[G[x] for x in sel]
    X=[dot(w,[dot(u,A)-h,dot(v,B)-h]) for w in vec_inv(u,v)]
    assert max(hi(abs(x)) for x in X)<hi(J(O['connector_bound']))
    for v,z in zip(X,Q['center']):assert lo(abs(v-J(z)))<mp.mpf('1e-12')
    for s,D in zip(sel,(A,B)):
        assert all(hi(dot(q,sub(D,X))-h)<0 for z,q in enumerate(G) if z!=s)
    # Verify there is no other valid contact branch in the connector tube.
    for i,j in itertools.product(range(8),repeat=2):
        if [i,j]==sel:continue
        u,v=G[i],G[j]
        if i//4==j//4 and i%2==j%2:
            sg=1 if (i%4-j%4)%4==0 else -1
            g=abs(dot(v,B)-h-sg*(dot(u,A)-h))
            assert lo(g)>mp.mpf('1e-7')
        else:
            Y=[dot(w,[dot(u,A)-h,dot(v,B)-h]) for w in vec_inv(u,v)]
            if max(lo(abs(x)) for x in Y)>hi(J(O['connector_bound'])):continue
            assert max(lo(dot(q,sub(D,Y))-h) for D in(A,B) for q in G)>0
    M=[];D2=[];H=h0(th,J(0));Q0=faces(th,J(0))
    for f,base in zip(Q['blockers'],(N,W)):
        F=[H-dot(q,sub(base,X)) for q in Q0];r=f['normal'];v=F[r]
        if all(lo(a)>=hi(v) for i,a in enumerate(F) if i!=r):pass
        else:assert min(lo(z) for z in F)+mp.mpf('1e-30')>=hi(v),(r,F)
        if lo(v)>0:val=v
        else:assert hi(v)<0;val=J(0)
        assert lo(abs(val-J(f['lower_movement'])))<mp.mpf('1e-12')
        M.append(out(lo(val)))
        D2.append(add(base,mul(val,Q0[r])))
    # Both isolated blockers can indeed move to their nearest separating
    # planes simultaneously; other held S13 material is not claimed clear.
    for D,a in [(A,O['beta']),(B,O['beta']),(D2[0],J(0)),(D2[1],J(0))]:
        for E in D2:
            if D is E:continue
            assert max(lo(dot(n,sub(E,D))-h0(a,J(0))) for n in faces(a,J(0)))>0
    return X,M

def soft_check(P,th,O,X,Z):
    V=list(itertools.product([J('-.5'),J('.5')],repeat=2))
    R=J(O['rounded_r'])
    b=[[a*x+b0*y for a,b0 in zip(nvec(th),nvec(th+I.pi/2))] for x,y in V]
    E=[mul(1-2*R,add(u,v)) for u,v in itertools.product(b,V)]
    M=[]
    for D,z in zip(P[2:],Z):
        if not z['entire_box_excluded']: M.append(None);continue
        guards=[]
        corners=set(itertools.product([-O['guard'],O['local_grid_bound']],[-O['local_grid_bound'],O['guard']]))
        assert len(z['cert'])==4 and set(tuple(x[:2]) for x in z['cert'])==corners
        for x in z['cert']:
            p,q,i,j,s,t0=x;s=J(s);assert lo(s)>=0 and hi(s)<=1
            F=add(mul(1-s,E[i]),mul(s,E[j]))
            d=add(sub(D,X),[J(p),J(q)])
            C=sub(d,F);L=2*R-I.sqrt(dot(C,C))
            assert lo(L)>mp.mpf('1e-9')
            guards.append(lo(L))
        M.append(out(min(guards)))
    return M

def coherent(A,B,beta,rad,cap,tol):
    # Both band mates use beta, and the proposed connector matches it.
    # Their hard Minkowski contact regions are oriented squares of side two.
    G=[nvec(beta+k*I.pi/2) for k in range(4)]
    X0=[];O=[]
    for a,b in itertools.product(range(4),repeat=2):
        u,v=G[a],G[b];rhs=[dot(u,A)-1,dot(v,B)-1]
        Gu,Gv=one(u),one(v)
        if a%2==b%2:
            sg=1 if a==b else -1
            q=abs(rhs[1]-sg*rhs[0])-rad*(Gu+Gv)-2*tol-cap*one(sub(v,mul(sg,u)))
            assert lo(q)>0;O.append(lo(q));continue
        M=vec_inv(u,v);X=[dot(x,rhs) for x in M]
        Y=[lo(dot(g,sub(D,X))-1) for i,D in enumerate((A,B)) for k,g in enumerate(G) if k!=[a,b][i]]
        if max(Y)<=0:
            assert max(hi(dot(g,sub(D,X))-1) for i,D in enumerate((A,B)) for k,g in enumerate(G) if k!=[a,b][i])<0
            X0.append(max(lo(abs(x)) for x in X))
        e=[rad*Gu+tol,rad*Gv+tol]
        z=max(lo(abs(x)-cap-dot(list(map(abs,p)),e)) for x,p in zip(X,M))
        if z>0:O.append(z);continue
        z=[]
        for i,D in enumerate((A,B)):
            for n in G:
                k=[dot(n,x) for x in transpose(M)]
                C=sub(n,mul(k[i],(u,v)[i]))
                err=rad*(one(C)+abs(k[1-i])*[Gu,Gv][1-i])+tol*one(k)
                z.append(lo(dot(n,sub(D,X))-1-err-tol))
        assert max(z)>0
        O.append(max(z))
    assert len(X0)==2 and len(O)==16
    return dict(minimum_frozen_mate_connector_infinity_motion=out(min(X0)),
                certified_exclusion_with_mate_radius='.020',cage_connector_radius='.150',
                branches_checked=len(O),min_guard=out(min(O)))

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    p=d/'join.json';O=json.loads(p.read_bytes());sb=Path('submission_13.csv');nb=Path('autoresearch/common/official_v20.ipynb')
    assert O['baseline_sha']==sha(sb)=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
    assert O['v20']==sha(nb)=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    with open(sb) as f:
        h=next(f);R=[x for x in f if x.split(',',2)[1]=='178']
    T=sorted(csv.DictReader([h,*R]),key=lambda x:int(x['square_id']))
    raw=[tuple(t[k] for k in ('x','y','angle')) for t in T];P=[list(map(J,t)) for t in raw]
    val=verify((178,raw));assert val[2] is not None
    routes={'decimal':val[2]}
    py=verify((178,[tuple(repr(float(x)) for x in t) for t in raw]));assert py[2] is not None
    routes['python_float']=py[2]
    for name,precision in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        text=pd.read_csv(io.StringIO(h+''.join(R)),float_precision=precision).to_csv(index=False)
        z=[tuple(r[k] for k in ('x','y','angle')) for r in csv.DictReader(io.StringIO(text))]
        check=verify((178,z));assert check[2] is not None
        routes[name]=check[2]
    source_box=J(O['container_half'])
    assert all(hi(abs(x[a])+h0(x[2],J(0))-J('.5'))<lo(source_box) for a in range(2) for x in P)
    E=[i for i,x in enumerate(P) if hi(abs(x[2]))>1.e-7]
    assert len(E)==32 and len({T[i]['angle'] for i in E})==1
    Z={tuple(x):src(P,*x) for x in itertools.combinations(E,2)};C=comps(P,E,Z)
    assert C==O['tilted_components'] and list(map(len,C))==[8,16,8]
    D=[]
    z0=J(O['contact_tolerance']);r=J(O['rounded_r']);t=deg(5)
    gain=(2*h0(t,J(0))-2);soft=(1-2*r)*gain
    for z in O['direct']:
        i,j=z['cut'];L=[(Z[tuple(sorted((a,b)))],a,b) for a,b in itertools.product(C[i],C[j])]
        m=min(x[0][0] for x in L);_,a,b=z['closest']
        assert abs(Z[tuple(sorted((a,b)))][0]-m)<mp.mpf('1e-10')
        R=[(a,b) for p,a,b in L if p[1]<hi(J('.08')+gain+z0)]
        assert set(R)=={(a,b) for _,a,b in z['within_m04_t5']}
        D.append(dict(cut=z['cut'],minimum_old_gap=out(m),eligible_m04_t5=R,
                      fixed_angle_rel_translation=out(lo(J(m)-z0)),
                      hard_5deg_rel_translation=out(lo(J(m)-gain-z0)),
                      soft_5deg_rel_translation=out(lo(J(m)-soft-z0))))
    U=[]
    for L0 in O['local']:
        c,i,j,N,W,s=L0['labels'];L=[mul(s,sub(P[u][:2],P[c][:2])) for u in (i,j,N,W)];O['beta']=P[i][2]
        paths=L0['wall_paths'];Q={}
        for key,(sg,V) in paths.items():
            a,k=map(int,key.split(':'));assert V[0]==k and sg==s*(-1 if a==0 else 1)
            assert all(T[u]['angle']=='0.0' for u in V)
            assert all(hi(abs(sg*(P[v][a]-P[u][a])-1))+hi(abs(P[v][1-a]-P[u][1-a]))<1.e-10 for u,v in zip(V[:-1],V[1:]))
            b=source_box-J('.5')-sg*P[k][a]-(len(V)-1)
            assert hi(b)<lo(J(O['guard']))
            Q[key]=dict(path=V,unrounded_guard=out(hi(b)))
        assert all(abs(src(P,c,t)[1])<mp.mpf('1e-10') for t in (i,j,N,W))
        S=[]
        for theta in (-5,5):
            th=deg(theta);G=faces(th,P[i][2]);h=h0(th,P[i][2])
            X,M=exact_local(L,th,G,h,O,L0['hard_link'][str(theta)])
            B=soft_check(L,th,O,X,L0['soft_at_hard_link'][str(theta)])
            assert any(x is not None for x in B)
            S.append(dict(angle=theta,chosen_center=[out(lo(x)) for x in X],blocker_min_motions=M,soft_arc_box_guards=B))
        E0=[]
        for data in L0['guarded_branches']:
            g0=deg(data['grid_angle_tolerance']);mm=J(data['mate_radius']);t=deg(data['angle'])
            G=faces(t,O['beta']);h=h0(t,O['beta'])
            # Under this clearance, orthogonal separators cannot release an
            # old chain edge; direction preserving projection works at min support 1.
            e=J(O['local_grid_bound'])
            assert hi(2*e+(1+2*e)*I.sin(g0))<1
            assert len(data['branches'])==64
            V=[branch(L0['labels'],G,h,L,O,source_box,paths,s,t,w,g0,mm,z0) for w in data['branches']]
            assert all(x is not None for x in V)==data['closed']
            E0.append([data['angle'],data['mate_radius'],data['grid_angle_tolerance'],sum(x is None for x in V),
                       out(min(x for x in V if x is not None))])
        U.append(dict(connector=c,exact_hard_local=S,verified_wall_paths=Q,guarded_branch_bounds=E0,
                      coherent_bearing=coherent(L[0],L[1],O['beta'],J('.020'),J('.150'),J(O['contact_tolerance']))))
    r=J(O['rounded_r']);p0=(abs(I.cos(deg(5)))+abs(I.sin(deg(5)))-1)/2
    out0=dict(primary_sha=sha(p),source_four_routes=routes,source_v20_side=val[2],source_v20_sha=O['v20'],direct_cuts=D,local=U,
              pure_fixed_axis=dict(hard_outward=out(lo(p0)),soft_outward=out(lo((1-2*r)*p0))))
    (d/'audit.json').write_text(json.dumps(out0,indent=2)+'\n')
    print(val[2],D,[x['exact_hard_local'] for x in U],flush=True)

if __name__=='__main__':main()
