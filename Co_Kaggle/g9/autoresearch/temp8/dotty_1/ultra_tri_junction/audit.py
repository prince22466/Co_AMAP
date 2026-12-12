"""Independent rational support audit of the actual three-grain controls."""
from collections import Counter,deque
from fractions import Fraction as F
import argparse,hashlib,itertools,json,math
from pathlib import Path
from ..ultra_58_crossweave.receipt import audit as v20_audit
X=(F(1),F(0));Y=(F(0),F(1));HALF=F(1,2)
def pt(v):return tuple(map(F,v))
def rect(R):
    p,n,w,l=R;return pt(p),pt(n),F(w),F(l)
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def t(a):return (-a[1],a[0])
def sub(a,b):return tuple(u-v for u,v in zip(a,b))
def support(a,r):
    _,n,w,l=r
    return (w*abs(dot(a,n))+l*abs(dot(a,t(n))))/2
def separate(A,B):
    p,n,_,_=A;q,m,_,_=B
    return max(abs(dot(a,sub(p,q)))-support(a,A)-support(a,B) for a in (n,m,t(n),t(m)))
def slice_r(r,z,axis):
    p,n,_,_=r
    rr=-F(100);ss=F(100)
    for a in (n,t(n)):
        b=dot(a,p)-a[axis]*z; h=support(a,r);c=a[1-axis]
        if not c:
            if abs(b)>=h:return None
            continue
        x,y=sorted(((b-h)/c,(b+h)/c))
        rr=max(rr,x);ss=min(ss,y)
    return (rr,ss) if rr<ss else None
def lines(R,K,U,axis):
    S=[]
    for z in U:
        old=0
        for a,b in sorted(x for r in R if (x:=slice_r(r,z,axis)) is not None)+[(K,K)]:
            k=math.floor(a-old)
            if k>0:S.append((z,old,a,k))
            old=max(old,b)
    return S
def upper(U,V):
    p=len(U);q=len(V);L=p+q+2;T=L-1
    C=[[0]*L for _ in range(L)]
    for i,(z,a,b,k) in enumerate(U):
        C[0][i+1]=k
        for j,(x,c,d,m) in enumerate(V):
            if a<=x<=b and c<=z<=d:C[i+1][p+j+1]=1
    for j,(_,_,_,k) in enumerate(V):C[p+j+1][T]=k
    M=[a.copy() for a in C];v=0
    while True:
        S=[None]*L;S[0]=0;D=deque((0,))
        while D and S[T] is None:
            i=D.popleft()
            for j,k in enumerate(M[i]):
                if k and S[j] is None:S[j]=i;D.append(j)
        if S[T] is None:
            assert v==sum(C[i][j] for i in range(L) if S[i] is not None for j in range(L) if S[j] is None)
            return v
        j=T
        while j:
            i=S[j];M[i][j]-=1;M[j][i]+=1;j=i
        v+=1

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);o=p.parse_args();d=o.d
    q=d/'receipt.json';R=json.loads(q.read_text())
    L=[];pairs=0;guards=[];repeat_caps=0
    for a in R['ledger']:
        K=a['K'];N=list(map(pt,a['normals']));lam=pt(a['lambda_'])
        rr=pt(a['rad']);P=(F(K,2),F(K,2))
        assert min(lam)>0
        assert all(sum(x*y[i] for x,y in zip(lam,N))==0 for i in range(2))
        assert all(dot(n,n)==1 for n in N)
        B=[sum(l*support(n,(P,e,F(1),F(1))) for l,n in zip(lam,N))/sum(lam) for e in N]
        assert B==list(map(F,a['face_min'])) and rr[0]<min(B)<rr[1]
        for j,p in enumerate(a['profiles']):
            closed=[rect(r) for r in p['closed_rect']]
            opened=[rect(r) for r in p['opened_rect']]
            A=[(pt(c),X,F(1),F(1)) for c in p['axis']]
            enter=opened[-1]
            assert enter[1] in N and enter[2:]==(1,1)
            assert all(dot(n,sub(enter[0],P))+support(n,enter)<rr[1] for n in N)
            for s,k in ((closed,0),(opened,1)):
                for r in s+A:
                    for m,z in zip((X,Y),r[0]):
                        h=support(m,r);assert h<=z<=K-h
                for u,v in itertools.combinations(s+A,2):assert separate(u,v)>=0;pairs+=1
                assert sum(r[2]*r[3] for r in s+A)==p['closed']+k
            assert p['opened']==p['closed']+1
            Xc,Yc=list(map(pt,p['strikes']))
            for Z in (Xc,Yc):
                V=(0,)+Z+(K,);assert max(y-x for x,y in zip(V[:-1],V[1:]))<1
            c=upper(lines(opened,K,Xc,0),lines(opened,K,Yc,1))
            assert c+p['rail']+1==p['upper'];repeat_caps+=1
            if p['physical_guard']:
                for n,i in zip(N,closed):
                    a=t(n);del_=F(1,50)
                    assert i[1]==n and i[2]>=1
                    assert dot(n,sub(i[0],P))-i[2]/2==rr[0]
                    assert dot(n,sub(enter[0],P))+del_*sum(map(abs,n))<rr[0]
                    assert abs(dot(a,sub(enter[0],i[0])))+del_*sum(map(abs,a))+F(177,250)<=i[3]/2
                assert 2*F(1,50)*F(177,125)<1  # two centers cannot coexist inside the window
                guards.append((K,j,p['opened']))
            L.append((K,p['opened'],p['upper']))
    E={}
    for name,p in R['controls'].items():
        N=p['n'];K=R['fixture']['K'];a=v20_audit(d/'controls'/name/p['file'],K+6+1e-5)
        assert a['side']==p['side'] and json.loads(json.dumps(a['routes']))==p['routes']
        E[name]=N
    A=dict(primary_sha=hashlib.sha256(q.read_bytes()).hexdigest(),rational_collision_pairs=pairs,
           replayed_fixed_profile_caps=repeat_caps,physical_center_guarded=guards,
           all_sampled_caps_below_density_gate=all(M<K*K-2 for K,n,M in L),
           by_size=[dict(K=k,best=max(n for K,n,M in L if K==k),max_upper=max(M for K,n,M in L if K==k))
                    for k in sorted(set(K for K,n,M in L))],four_route_controls=E)
    (d/'audit.json').write_text(json.dumps(A,indent=2)+'\n')
    print(A,flush=True)
if __name__=='__main__':main()
