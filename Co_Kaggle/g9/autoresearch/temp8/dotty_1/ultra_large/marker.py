"""Exact arithmetic marker-count certificate for rational-angle tiled rectangular grains."""
import argparse, itertools, json, math
from fractions import Fraction
from pathlib import Path
import numpy as np
from .rational import FAMILIES
S=Path(__file__).parent
def minmarkers(m,n,p,q):
    # q*U-p*V ≡ 0 (mod D), and hence V ≡ h*U (mod D).
    D=p*p+q*q
    h=(q*pow(p,-1,D))%D
    W=math.isqrt(m*m*D);H=math.isqrt(n*n*D)
    qW,rW=divmod(W,D);qH,rH=divmod(H,D)
    x=[0]*D
    for j in range(rW):x[h*j%D]+=1
    current=sum(x[:rH]);a=current
    for b in range(1,D):
        current+=x[(b+rH-1)%D]-x[b-1]
        a=min(a,current)
    return W*qH+qW*rH+a
def checks():
    errors=[];solves=0
    for p,q in ((1,1),(1,2),(2,3),(3,4),(1,5),(5,7)):
        D=p*p+q*q;h=q*pow(p,-1,D)%D
        for m,n in itertools.product(range(1,8),repeat=2):
            W,H=math.isqrt(m*m*D),math.isqrt(n*n*D)
            reference=min(sum(1 for u in range(W) for v in range(a,a+H) if (v-h*u)%D==0) for a in range(D))
            actual=minmarkers(m,n,p,q)
            assert actual==reference,(p,q,m,n,actual,reference)
            solves+=1
    # Analytic scalar fixtures: one central diagonal square can avoid all
    # lattice points; canonical 12x12 diagonal block consumes at least 128.
    assert minmarkers(1,1,1,1)==0 and minmarkers(12,12,1,1)==128
    return dict(explicit_congruence_enumerations=solves,check12x12=128,central_one=0)
def grain(L,m,n,p,q):
    D=p*p+q*q;S0=L.numerator;Ds=L.denominator
    x=m*q+n*p;y=m*p+n*q
    if Ds*Ds*max(x*x,y*y)>D*S0*S0:return None
    mark=minmarkers(m,n,p,q)
    return dict(m=m,n=n,p=p,q=q,credit=m*n-mark,markers=mark,area=m*n,
                world_half=[x/(2*math.sqrt(D)),y/(2*math.sqrt(D))])
def pairfit(a,b,L):
    # There is no restriction on the angle between the two rectangles.
    # Reflections and quarter turns include both opposite and same handedness.
    def variants(t):
        theta=math.atan2(t['p'],t['q'])
        return (theta,-theta,theta+math.pi/2,-theta+math.pi/2)
    for k,i in itertools.product(range(2),range(4)):
        t0=variants(a)[k]
        t1=variants(b)[i]
        xA,yA=a['world_half'];xB,yB=b['world_half']
        if i>=2:xB,yB=yB,xB
        Dx=L-xA-xB;Dy=L-yA-yB
        if Dx<0 or Dy<0:continue
        for t in (t0,t0+math.pi/2,t1,t1+math.pi/2):
            H=.5*(a['m']*abs(math.cos(t-t0))+a['n']*abs(math.sin(t-t0))+b['m']*abs(math.cos(t-t1))+b['n']*abs(math.sin(t-t1)))
            slope=abs(math.cos(t))*Dx+abs(math.sin(t))*Dy
            if slope>=H-2e-10:return [t0,t1,t,slope-H+2e-10]
    return None
def scan(n,L):
    L0=Fraction(str(L));k=math.floor(L)
    shapes=[];by=[]
    for p,q in FAMILIES:
        A=[]
        for m in range(1,math.floor(L*math.hypot(p,q)/q)+1):
            for z in range(1,m+1):
                a=grain(L0,m,z,p,q)
                if a is not None:A.append(a)
        ref=max(A,key=lambda a:a['credit'])
        by.append(dict(p=p,q=q,shapes=len(A),best=ref,upper=k*k+ref['credit']))
        shapes.extend(A)
    stand=max(shapes,key=lambda a:a['credit'])
    # Only positivity and exact rational wall fitting are used for one grain.
    # For two grains, pairfit is an optimistic SAT bound with floating guard.
    two=(0,None)
    C=sorted((x for x in shapes if x['credit']>0),key=lambda x:-x['credit'])
    relationships=0;feasible=0
    for i,a in enumerate(C):
        if 2*a['credit']<=two[0]:break
        for b in C[i:]:
            c=a['credit']+b['credit']
            if c<=two[0]:break
            if a['p']*b['q']==b['p']*a['q']:continue
            if a['area']+b['area']>n:continue
            relationships+=1
            r=pairfit(a,b,L)
            if r:
                feasible+=1
                two=(c,[a,b,r])
    return dict(n=n,L=L,one_upper=k*k+stand['credit'],max_one_shape=stand,two_unequal_upper=k*k+two[0],max_pair=two[1],eligible_shapes=len(shapes),pairs_checked=relationships,coexisting_pairs_update=feasible,families=by)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    arg=a.parse_args()
    o=Path(arg.out)
    jobs=[(344,18.99072),(345,18.988),(357,18.988),(384,19.988),(395,19.988),(318,17.988),(309,17.988),(250,15.988),(282,16.988),(480,21.988),(529,22.988),(5,2.70711)]
    out=dict(controls=checks(),scans=[])
    for n,L in jobs:
        r=scan(n,L)
        out['scans'].append(r)
        print(n,L,r['one_upper'],r['two_unequal_upper'],r['max_one_shape'],r['pairs_checked'],flush=True)
        o.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
