"""Rational coincident-period, unequal-bearing unit-square interfaces."""
from collections import defaultdict
from fractions import Fraction as F
from heapq import heappush,heappop
import argparse,itertools,math,hashlib,json
from pathlib import Path

AX=(1,0,1);P5=(4,3,5);P13=(12,5,13);P17=(15,8,17);P25=(24,7,25);P29=(21,20,29)
def rev(q):return(q[0],-q[1],q[2])
CASES=[(AX,AX),(P5,P5),(P13,P13),(AX,P5),(AX,P13),(AX,P17),(AX,P25),(AX,P29),
       (P5,rev(P5)),(P13,rev(P13)),(P5,P25),(P5,rev(P25)),(P5,P13),(P13,P17),((63,16,65),(56,33,65))]

def cross(a,b,c):return((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
def hull(z):
    Z=sorted(set(z));a=[];b=[]
    for U,V in ((Z,a),(Z[::-1],b)):
        for k in U:
            while len(V)>1 and cross(V[-2],V[-1],k)<=0:V.pop()
            V.append(k)
    return a[:-1]+b[:-1]

def vertices(Q):
    p,q,d=Q;assert math.gcd(p,abs(q))==1 and d*d==p*p+q*q
    return [(F(i*p-j*q,2*d),F(i*q+j*p,2*d)) for i,j in itertools.product((-1,1),repeat=2)]

def extended(p,q):
    if q==0:return abs(p),(1 if p>=0 else -1),0
    g,t,u=extended(q,p%q);return g,u,t-(p//q)*u

def phase(Q,n):
    p,q,d=Q;g,i,j=extended(q,p)
    assert g==1 and q*i+p*j==1
    return F(n*(p*i-q*j),d)%d

def outline(A,B):
    H=hull((x+a,y+b) for (x,y),(a,b) in itertools.product(vertices(A),vertices(B)))
    lo=min(x for x,y in H);hi=max(x for x,y in H)
    U=[]
    for p,q in zip(H,H[1:]+H[:1]):
        if p[0]<=q[0]:continue
        m=(q[1]-p[1])/(q[0]-p[0]);c=q[1]-m*q[0]
        U.append((q[0],p[0],m,c))
    return lo,hi,max(y for x,y in H),U

def pieces(A,B):
    ax,ay,d=A;bx,by,e=B
    P=math.gcd(d,e); l,r,H,U=outline(A,B)
    W=F(1,2*d)+F(1,2*e)
    C={(F(0),F(P),F(0),W,True,True)}
    for k in range(math.floor((H-W)*d)+1):
        q=phase(A,k)
        for j in range(math.floor((H-W-F(k,d))*e)+1):
            g=F(k,d)+F(j,e)
            c0=(q-phase(B,-j))%P
            for n in range(math.ceil((l-c0)/P),math.floor((r+P-c0)/P)+1):
                z=c0+n*P
                for u,v,m,b in U:
                    s=z-v;t=z-u
                    if t<0 or s>P or s==t:continue
                    cl=(s<0 or v!=r);cr=(t>P or u!=l)
                    # A segment reduced to only one point cannot be
                    # physically relevant unless both endpoint flags hold.
                    s=max(F(0),s);t=min(F(P),t)
                    c=m*z+b-g
                    if s<t and max(c-m*s,c-m*t)>W:
                        C.add((s,t,-m,c,cl,cr))
    return P,math.lcm(d,e),H,W,sorted(C)

def check_at(C,x):
    H=[]
    for s,t,m,b,l,r in C:
        if (s<x or (s==x and l)) and (x<t or (x==t and r)):H.append(m*x+b)
    return max(H)

def minimize(C):
    E=defaultdict(lambda:[[],[]]);heaps=defaultdict(list);live=set()
    for i,(s,t,m,b,l,r) in enumerate(C):E[s][0].append(i);E[t][1].append(i)
    X=sorted(E);best=(F(10),F(0));counts=[0,0]
    def add(i):live.add(i);heappush(heaps[C[i][2]],(-C[i][3],i))
    def remove(i):live.discard(i)
    def top():
        T=[]
        for m,H in heaps.items():
            while H and H[0][1] not in live:heappop(H)
            if H:T.append((m,-H[0][0]))
        return T
    def use(x,U):
        nonlocal best
        v=max(m*x+b for m,b in U)
        best=min(best,(v,x));counts[0]+=1
    for j,x in enumerate(X):
        start,end=E[x]
        for i in end:
            if not C[i][5]:remove(i)
        for i in start:
            if C[i][4]:add(i)
        use(x,top())
        for i in end:remove(i)
        for i in start:
            if not C[i][4]:add(i)
        if j+1==len(X):break
        y=X[j+1];T=top();M={(x+y)/2}
        for (a,b),(c,d) in itertools.combinations(T,2):
            e=(d-b)/(a-c)
            if x<e<y:M.add(e)
        for z in M:use(z,T)
        counts[1]+=1
    return best,counts

def num(a):return {'exact':str(a),'float':float(a)}
def profile(A,B):
    P,T,cut,W,C=pieces(A,B)
    (h,s),count=minimize(C)
    assert h>=W and h<=cut and check_at(C,s)==h
    assert all(check_at(C,F(i*P,79))>=h for i in range(80))
    return dict(A=A,B=B,phase_period=P,physical_period=T,
        h=num(h),phase=num(s),cut=num(cut),zero_layer=num(W),waste_per_length=num(h-W),
        cut_waste=num(cut-W),saving_per_length=num(cut-h),relaxed_pieces=len(C),visited=count)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path);a=p.parse_args()
    out=[]
    for A,B in CASES:
        r=profile(A,B);out.append(r)
        if A==B:assert r['waste_per_length']['float']==0
        print(A,B,'period',r['physical_period'],'phase',r['phase']['exact'],
            'waste',r['waste_per_length']['exact'],'saved',r['saving_per_length']['exact'],
            'pieces',r['relaxed_pieces'],flush=True)
        a.path.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
