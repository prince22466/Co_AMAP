"""Three unequal rational grain faces, one exactly screened triangle inlet."""
from fractions import Fraction as F
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ..ultra_318.strike import verts,intra,validate,V20
from ..ultra_58_crossweave.receipt import audit as v20_audit
from ..ultra_58_crop.crop import BASE

NS=(((4,3,5),(-12,5,13),(7,-24,25)),
    ((12,5,13),(-20,21,29),(-7,-24,25)),
    ((15,8,17),(-21,20,29),(-16,-63,65)))
AX=(F(1),F(0));AY=(F(0),F(1))
EPS=F(1,100);G=F(1,10000000)
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def mul(s,a):return tuple(s*x for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def perp(a):return (-a[1],a[0])
def supp(a,u,de,le):return (de*abs(dot(a,u))+le*abs(dot(a,perp(u))))/2
def inter(a,b,d,e):
    c=cross(a,b);assert c
    return ((d*b[1]-e*a[1])/c,(a[0]*e-b[0]*d)/c)
def geometry(tr):
    N=[(F(x,d),F(y,d)) for x,y,d in tr]
    S=[cross(N[(i+1)%3],N[(i+2)%3]) for i in range(3)]
    assert min(S)>0 and all(dot(N[i],N[i])==1 for i in range(3))
    # Positive support sum is strictly concave between the zeros of
    # absolute dot factors. An angle attaining its all-angle minimum is
    # one of these three normals, modulo a square's quarter-turn symmetry.
    R=[sum(s*supp(n,u,1,1) for n,s in zip(N,S))/sum(S) for u in N]
    k=min(range(3),key=lambda k:R[k]);r=R[k];u=N[k]
    rhs=[r-supp(n,u,1,1) for n in N]
    p=inter(*N[:2],*rhs[:2])
    assert all(dot(n,p)==w for n,w in zip(N,rhs))
    return N,S,R,k,p
def verts_tri(N,r):return [inter(N[i],N[(i+1)%3],r,r) for i in range(3)]
def area_tri(N,r):
    P=verts_tri(N,r);return abs(sum(cross(a,b) for a,b in zip(P,P[1:]+P[:1])))/2
def det(A,B,C):return dot(A,cross3(B,C))
def cross3(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sat3(W,L):
    # Tangential coordinate only. Candidate rational vertex from
    # intersection of three planes (the compact box ensures a vertex).
    good=lambda p:all(dot(a,p)<=c for a,c in L)
    X=[[v[0],(v[0]+v[1])/2,v[1]] for v in W]
    for p in itertools.product(*X):
        if good(p):return p
    for (a,ac),(b,bc),(c,cc) in itertools.combinations(L,3):
        t=det(a,b,c)
        if not t:continue
        n=add(mul(ac,cross3(b,c)),add(mul(bc,cross3(c,a)),mul(cc,cross3(a,b))))
        p=mul(1/t,n)
        if good(p):return p
    return None

def limit(N,rr,K,i,d,m,cone,pocket=None):
    n=N[i];v=perp(n)
    O=[add((F(K,2),F(K,2)),mul(r+F(d,2),n)) for r in rr]
    lo=-F(100);hi=F(100)
    for C,r in zip(O,rr):
        for a,b,j in zip((AX,AY),C,v):
            low=supp(a,n,d,m)+G;high=K-low
            if j:
                x,y=sorted(((low-b)/j,(high-b)/j));lo=max(lo,x);hi=min(hi,y)
            elif not(low<=b<=high):return None
        if cone:
            X=[dot(v,inter(n,N[k],r,r)) for k in range(3) if k!=i]
            lo=max(lo,min(X)+F(m,2)+G);hi=min(hi,max(X)-F(m,2)-G)
    if pocket is not None:
        # The complete projection of a unit at any bearing around
        # every center in p±.02 lies within the physical rail face.
        z=dot(v,pocket);erosion=F(177,250)+F(1,50)*sum(map(abs,v))
        lo=max(lo,z-F(m,2)+erosion);hi=min(hi,z+F(m,2)-erosion)
    return ((lo,hi),O,d,m)

def option(N,R,W,i,j,guard=G):
    n=N[i];p=N[j];u=perp(n);v=perp(p)
    _,O,d,m=R[i];_,P,e,k=R[j]
    clauses=[]
    for a0 in (n,p,u,v):
        for a in (a0,mul(-1,a0)):
            rhs=min(dot(a,sub(c,b)) for b,c in zip(O,P))-supp(a,n,d,m)-supp(a,p,e,k)-guard
            q=[F(0)]*3;q[i]=dot(a,u);q[j]=-dot(a,v)
            best=sum(min(q[t]*W[t][0],q[t]*W[t][1]) for t in (i,j))
            if best<=rhs:clauses.append((q,rhs))
    return clauses

def place(N,R):
    W=[r[0] for r in R]
    if any(w[0]>w[1] for w in W):return None
    B=[];changes=[]
    for i,(lo,hi) in enumerate(W):
        a,b=[F(0)]*3,[F(0)]*3;a[i]=F(1);b[i]=F(-1)
        B.extend(((a,hi),(b,-lo)))
    for i,j in itertools.combinations(range(3),2):
        X=option(N,R,W,i,j)
        if not X:return None
        changes.append(X)
    for comb in itertools.product(*changes):
        p=sat3(W,B+list(comb))
        if p is not None:return tuple(p)
    return None

def rects(N,R,t,state):
    return [((add(O[state],mul(p,perp(n)))),n,d,m) for n,(_,O,d,m),p in zip(N,R,t)]
def shapes(N,rr,K,cone,pocket=None):
    FQ=[]
    for i in range(3):
        V=[]
        for d in (1,2):
            for m in range(1,6):
                a=limit(N,rr,K,i,d,m,cone,pocket)
                if a and a[0][0]<=a[0][1]:V.append(a)
        FQ.append(V)
    def score(p):return sum(x[2]*x[3] for x in p)
    J=sorted(itertools.product(*FQ),key=lambda p:-score(p))
    best=[];searched=0
    for r in J:
        if best and score(r)<score(best[0][0]):break
        searched+=1
        q=place(N,r)
        if q is not None:best.append((r,q))
        # The retained frontier only, not a claim about all translates.
        if len(best)>=4:break
    return best,searched,len(J)

def rectv(C,n,d,m):
    return [add(C,add(mul(F(i*d,2),n),mul(F(j*m,2),perp(n))))
            for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
def chord(P,x,axis):
    out=[]
    for a,b in zip(P,P[1:]+P[:1]):
        p=a[axis];q=b[axis]
        if p!=q and min(p,q)<=x<=max(p,q):
            i=1-axis;out.append(a[i]+(x-p)*(b[i]-a[i])/(q-p))
    if len(out)>1 and min(out)<max(out):return min(out),max(out)
    return None
def free(P,D,x,axis):
    used=sorted(z for p in P if (z:=chord(p,x,axis)) is not None)
    a=F(0);Z=[]
    for l,h in used+[(D,D)]:
        n=math.floor(l-a)
        if n>0:Z.append((x,a,l,n))
        a=max(a,h)
    return Z
def flow(H,V):
    p=len(H);q=len(V);L=p+q+2;T=L-1
    C=[[0]*L for _ in range(L)]
    for i,(x,a,b,k) in enumerate(H):
        C[0][i+1]=k
        for j,(y,l,h,m) in enumerate(V):
            if a<=y<=b and l<=x<=h:C[i+1][p+j+1]=1
    for j,(_,_,_,k) in enumerate(V):C[p+j+1][T]=k
    M=[a.copy() for a in C];v=0
    while True:
        t=collections.deque((0,));P=[-1]*L;P[0]=0
        while t and P[T]<0:
            i=t.popleft()
            for j,k in enumerate(M[i]):
                if k>0 and P[j]<0:P[j]=i;t.append(j)
        if P[T]<0:
            assert v==sum(C[i][j] for i in range(L) if P[i]>=0 for j in range(L) if P[j]<0)
            return v
        i=T
        while i:
            j=P[i];M[j][i]-=1;M[i][j]+=1;i=j
        v+=1

def upper(rect,K):
    P=[rectv(*r) for r in rect]; phi=(F(1,10),F(1,4),F(2,5),F(1,2),F(3,5),F(3,4),F(9,10))
    lines=[[p+i*F(999,1000) for i in range(K)] for p in phi]
    for X in lines:
        v=[0]+X+[K];assert max(y-x for x,y in zip(v,v[1:]))<1
    H=[[v for x in Z for v in free(P,K,x,0)] for Z in lines]
    V=[[v for y in Z for v in free(P,K,y,1)] for Z in lines]
    cap,i,j=min((flow(a,b),i,j) for i,a in enumerate(H) for j,b in enumerate(V))
    return cap,[[str(v) for v in lines[k]] for k in (i,j)]

def collide(P,r):
    C,n,d,m=r;V=sub(P,C)
    return all(abs(dot(a,V))<supp(a,n,d,m)+supp(a,AX,1,1) for a in (n,perp(n),AX,AY))
def lower(U,K):
    # Finite lower only. Cartesian phase/contact anchors are common
    # to the contracted and open constructions, and every selected
    # axial tile is verified in both.
    X=[F(1,2),F(K)-F(1,2)]
    base=[set(F(1,2)+F(i,8) for i in range(8*(K-1)+1)) for _ in range(2)]
    for a,n,d,m in U:
        for i in range(2):
            j=AX if i==0 else AY;h=supp(j,n,d,m)+F(1,2)
            for x in (a[i]-h,a[i]+h):
                base[i].update(x+t for t in range(-K,K+1) if X[0]<=x+t<=X[1])
    Z=[p for p in itertools.product(*map(sorted,base)) if not any(collide(p,r) for r in U)]
    if not Z:return [],0
    P=np.asarray(Z,float);M=cKDTree(P).query_pairs(1.0,p=np.inf,output_type='ndarray')
    M=M[np.all(abs(P[M[:,0]]-P[M[:,1]])<1-1.e-10,axis=1)]
    graph=[[] for _ in Z]
    for i,j in M:graph[i].append(int(j));graph[j].append(int(i))
    deg=np.array(list(map(len,graph)));best=[];r=np.random.default_rng(62529)
    for i in range(80):
        live=np.ones(len(Z),bool);selected=[]
        for j in np.argsort(deg+r.normal(0.,max(2.,np.mean(deg)*(.1+.10*(i%8))),len(Z))):
            if live[j]:selected.append(j);live[j]=False;live[graph[j]]=False
        if len(selected)>len(best):best=selected
    T=[Z[i] for i in best]
    assert all(max(abs(u-x),abs(v-y))>=1 for (u,v),(x,y) in itertools.combinations(T,2))
    return T,len(Z)

def corpus(rects,axis,K,wall):
    P=[];N=K+2*wall
    for C,n,d,m in rects:
        for i,j in itertools.product(range(d),range(m)):
            x,y=add(C,add(mul(F(2*i+1-d,2),n),mul(F(2*j+1-m,2),perp(n))))
            P.append((float(x)+wall,float(y)+wall,math.atan2(float(n[1]),float(n[0]))))
    P.extend((float(x)+wall,float(y)+wall,0.) for x,y in axis)
    P.extend((i+.5,j+.5,0.) for i,j in itertools.product(range(N),repeat=2)
            if min(i,j,N-i-1,N-j-1)<wall)
    P=np.array(P);P[:,:2]=(P[:,:2]-N/2)*(1+3.e-7)+N/2+5.e-6
    return P,N+1.e-5

def jsonable(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,(list,tuple)):return [jsonable(a) for a in v]
    if isinstance(v,dict):return {k:jsonable(w) for k,w in v.items()}
    return v

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('d',type=Path);o=a.parse_args();d=o.d
    def sha(v):return hashlib.sha256(Path(v).read_bytes()).hexdigest()
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    base=[];C=[]
    for K in (6,7):
        for j,tr in enumerate(NS):
            N,S,X,k,p=geometry(tr);r=X[k];rr=(r-EPS,r+EPS)
            c,n,m=shapes(N,rr,K,True);H,h,f=shapes(N,rr,K,False)
            J,y,z=shapes(N,rr,K,False,pocket=p)
            assert H
            center=(add(p,(F(K,2),F(K,2))),N[k],1,1)
            rec=dict(K=K,j=j,normals=N,lambda_=S,face_min=X,rad=list(rr),area=[area_tri(N,u) for u in rr],
                cone_rail_max=sum(x[2]*x[3] for x in c[0][0]) if c else 0,
                joint_rail_max=sum(x[2]*x[3] for x in H[0][0]),
                physically_guarded_rail_max=sum(x[2]*x[3] for x in J[0][0]) if J else 0,
                searched=[n,h,y],menus=[m,f,z],profiles=[])
            for (R,z),guard in [(x,False) for x in H]+[(x,True) for x in J[:1]]:
                A=rects(N,R,z,0);B=rects(N,R,z,1)
                ax,marks=upper(B+[center],K)
                N0=sum(p[2]*p[3] for p in A)
                U,Z=lower(A+B+[center],K)
                actual=N0+1+len(U)
                assert actual<=N0+1+ax
                vals=dict(physical_guard=guard,rail=N0,upper=N0+1+ax,opened=actual,closed=actual-1,axis=U,
                      axis_atlas=Z,opened_rect=B+[center],closed_rect=A,strikes=marks,tangent=z)
                rec['profiles'].append(vals);C.append((K,j,vals))
            base.append(rec)
            print(K,j,'cone/allow/physical',rec['cone_rail_max'],rec['joint_rail_max'],rec['physically_guarded_rail_max'],
                'tested',n,h,'possible',m,f,'whole',[(v['opened'],v['upper']) for v in rec['profiles']],flush=True)
    K,j,v=max(C,key=lambda a:(a[2]['physical_guard'],a[2]['opened']-a[0]**2,a[2]['opened'],a[2]['rail']))
    wall=3
    # This explicit collar adds no optimization and avoids all
    # currently reserved/parked physical counts; these are controls.
    out={}
    for name in ('closed','opened','intact'):
        rr=v[name+'_rect'] if name!='intact' else []
        ax=v['axis'] if name!='intact' else [(F(i,2),F(j,2)) for i,j in itertools.product(range(1,2*K,2),repeat=2)]
        P,L=corpus(rr,ax,K,wall);assert intra(P)>2.e-8
        dd=d/'controls'/name;dd.mkdir(exist_ok=True,parents=True)
        a=validate(dd,P,len(P),L);out[name]=dict(file=a['file'],**v20_audit(dd/a['file'],L))
    R=dict(ledger=base,fixture=dict(K=K,j=j,opened=v['opened'],closed=v['closed'],upper=v['upper'],physical_guard=v['physical_guard']),
           controls=out,baseline=BASE,notebook=V20,density_gate='K*K-2',
           density_gate_reached=any(x['opened']>=K*K-2 for K,j,x in C))
    (d/'receipt.json').write_text(json.dumps(jsonable(R),indent=2)+'\n')
    print(R['fixture'],{n:m['n'] for n,m in out.items()},R['density_gate_reached'],flush=True)
if __name__=='__main__':main()
