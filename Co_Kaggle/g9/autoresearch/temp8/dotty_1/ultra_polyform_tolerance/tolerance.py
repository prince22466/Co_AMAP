"""Non-rigid fixed-branch polyform recut with exact min-displacement certificate."""
from collections import Counter
import argparse,hashlib,itertools,json,math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from ..ultra_polyform.transfer import stencil,correspondence
from ..ultra_318.strike import verts,intra,validate,V20
from ..ultra_58_crossweave.receipt import audit as v20_audit
from ..ultra_58_crop.crop import BASE

G=F(1,10000000);H=F(1,2);RAD=F(1,25)
X=(F(1),F(0));Y=(F(0),F(1))
def sig(s):return (s>0)-(s<0)
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def sub(a,b):return tuple(u-v for u,v in zip(a,b))
def perp(a):return (-a[1],a[0])
def arr(a,b):return tuple(x+y for x,y in zip(a,b))
def support(n,u):return (abs(dot(n,u))+abs(dot(n,perp(u))))/2
def sep(a,b):
    C,u=a;D,v=b
    return max(abs(dot(n,sub(C,D)))-support(n,u)-support(n,v) for n in (u,v,perp(u),perp(v)))
def shape(t):
    return ((1-t*t)/(1+t*t),2*t/(1+t*t))
def su(u):return support(X,u)
def box(S):
    lo=tuple(min(p[i]-su(u) for p,u in S) for i in range(2))
    hi=tuple(max(p[i]+su(u) for p,u in S) for i in range(2))
    return lo,hi

def branches(nom,protect,B):
    # A single deterministic face choice, based on strongest nominal
    # axis separation. The chosen axis is enforced in exact rational
    # support coordinates, never a penalty or soft contact.
    lo,hi=B
    low=[[lo[k]+H+G for _ in nom] for k in range(2)]
    high=[[hi[k]-H-G for _ in nom] for k in range(2)]
    labels=[[['wall_low']*len(nom),['wall_high']*len(nom)] for j in range(2)]
    E=[[],[]]
    for i,p in enumerate(nom):
        for j,(q,u) in enumerate(protect):
            d=sub(p,q);h=su(u)+H+G
            k=max(range(2),key=lambda l:(abs(d[l]),-l))
            if d[k]>=0:
                a=q[k]+h
                if a>low[k][i]:low[k][i]=a;labels[k][0][i]=['held_low',j]
            else:
                a=q[k]-h
                if a<high[k][i]:high[k][i]=a;labels[k][1][i]=['held_high',j]
    for i,j in itertools.combinations(range(len(nom)),2):
        c=sub(nom[i],nom[j]);k=max(range(2),key=lambda l:(abs(c[l]),-l))
        a,b=(j,i) if c[k]>0 else (i,j)
        assert nom[b][k]-nom[a][k]>=1
        E[k].append((a,b))
    return low,high,E,labels

def robust_recut(nom,protect,B,r_allowed=RAD):
    """Pure conditional gate. Exact Fraction centres/supports on local axes."""
    low,high,E,labels=branches(nom,protect,B);n=len(nom)
    radii=[];proofs=[];allpaths=[]
    for k in range(2):
        D=[[None]*n for _ in range(n)]
        paths=[[None]*n for _ in range(n)]
        for i in range(n):D[i][i]=F(0);paths[i][i]=[i]
        for i,j in E[k]:D[i][j]=1+G;paths[i][j]=[i,j]
        for u,i,j in itertools.product(range(n),repeat=3):
            a,b=D[i][u],D[u][j]
            if a is not None and b is not None and (D[i][j] is None or a+b>D[i][j]):
                D[i][j]=a+b;paths[i][j]=paths[i][u][:-1]+paths[u][j]
        assert all(D[i][i]==0 for i in range(n))
        r=F(0);best=None
        for i,j in itertools.product(range(n),repeat=2):
            c=D[i][j]
            if c is None:continue
            bad=low[k][i]+c-high[k][j]
            if bad>0:
                return dict(status='fixed_branch_infeasible',axis=k,overrun=bad,path=paths[i][j],
                           lower=low[k][i],upper=high[k][j],contacts=[labels[k][0][i],labels[k][1][j]])
            M=[nom[i][k]+c-high[k][j],low[k][i]+c-nom[j][k],(nom[i][k]+c-nom[j][k])/2]
            for t,x in enumerate(M):
                if x>r:r=x;best=(t,paths[i][j],labels[k][0][i],labels[k][1][j])
        radii.append(r);proofs.append(best);allpaths.append(D)
    r=max(radii)
    if r>r_allowed:return dict(status='over_displacement_gate',needed=r,axis_radii=radii,requiring=proofs)
    Z=[]
    for j in range(n):
        U=[]
        for k,D in enumerate(allpaths):
            x=max(max(low[k][i],nom[i][k]-r)+D[i][j] for i in range(n) if D[i][j] is not None)
            assert x<=min(high[k][j],nom[j][k]+r)
            U.append(x)
        Z.append(tuple(U))
    assert max(abs(x-y) for a,b in zip(nom,Z) for x,y in zip(a,b))==r
    return dict(status='physical_candidate',needed=r,axis_radii=radii,requiring=proofs,
                centers=Z,edges=E,lower=low,upper=high)

def corners(p,u):
    return [arr(p,( (i*u[0]-j*u[1])/2,(i*u[1]+j*u[0])/2 )) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
def horizontal(P,y):
    Z=[]
    for a,b in zip(P,P[1:]+P[:1]):
        p,q=a[1],b[1]
        if p!=q and min(p,q)<=y<=max(p,q):
            Z.append(a[0]+(y-p)*(b[0]-a[0])/(q-p))
    # With a horizontal extreme boundary line the open obstacle may
    # contribute no interval; the selected cut y is generic in tests.
    if len(Z)>1 and min(Z)<max(Z) and min(y0 for x,y0 in P)<y<max(y0 for x,y0 in P):
        return min(Z),max(Z)
    return None

def inlet_certificate(S):
    low,high=box(S)
    same_width=max(y-x for x,y in zip(low,high))
    # Every square append that keeps the old bounding-square side
    # lies inside this larger rectangle, even if it protrudes along
    # what was formerly the shorter bounding axis.
    lo=tuple(y-same_width for y in high);hi=tuple(x+same_width for x in low)
    P=[corners(p,u) for p,u in S]
    # A unit's inscribed radius-1/2 disk has chord >.97 up to
    # 0.1 from its center. Exact rational strikes need not superpose
    # on the nominal motif rows and may use either adjacent row.
    D=F(1,10);gap=F(97,100);step=F(1,60);assert gap*gap+4*D*D<1
    least=lo[1]+H;last=hi[1]-H
    support_cuts=[];at=least;span_max=F(0)
    for k in range(math.ceil((hi[1]-lo[1])/step)):
        y=lo[1]+(k+F(2,7))*step
        if y+D<least or y-D>last:continue
        I=sorted(r for Q in P if (r:=horizontal(Q,y)) is not None)
        v=lo[0];w=F(0)
        for a,b in I+[(hi[0],hi[0])]:
            w=max(w,a-v);v=max(v,b)
        if w>=gap:continue
        if y-D<=at<=y+D:
            at=y+D;support_cuts.append((y,w));span_max=max(span_max,w)
        if at>=last:break
    return dict(complete=at>=last,range=[least,last],last_covered=at,
                chord_radius=D,max_covered_gap=span_max,slices=support_cuts,
                envelope=[lo,hi],same_width=same_width)

def row_impossibility(protect,nom,B,radius=RAD):
    # The four (nominal) bottom-row centres are all within radius of
    # a shared strand. At that strand their inscribed-circle chords
    # are strictly longer than .996 for any bearing.
    threshold=F(249,250);assert threshold**2+(2*radius)**2<1
    y=nom[0][1];ids=[j for j,(x,z) in enumerate(nom) if z==y]
    assert len(ids)==4
    lo,hi=B
    S=sorted(c for p,u in protect if (c:=horizontal(corners(p,u),y)) is not None)
    a=lo[0];C=[]
    for b,f in S+[(hi[0],hi[0])]:
        if a<b:C.append((a,b))
        a=max(a,f)
    Q=[c for c in C if all(c[0]<=nom[i][0]-radius and nom[i][0]+radius<=c[1] for i in ids)]
    if not Q:return dict(proved=False)
    assert len(Q)==1
    a,b=Q[0]
    return dict(proved=b-a<4*threshold,common_gap=[a,b],length=b-a,
          minimum_four_chord_width=4*threshold,indices=ids,strike=y,budget=radius,
          slack=4*threshold-(b-a))

def controls(case):
    # (different alpha, x spread, y spread, protected tilt strength,
    # seed, symmetric aperture restriction applied to two y=.5 posts
    # of the surrounding ring). No target count or fit is involved.
    alpha,sx,sy,tmax,seed,narrow=case
    hs,A,B,L,V,e=stencil(alpha)
    Z=hs+e+A+B
    r=np.random.default_rng(seed)
    P=[]
    for i,(x,y) in enumerate(Z):
        p=(3+F(1,10000)+(x-2)*sx,3+F(1,10000)+(y-2)*sy)
        # Reproducible small independent motion in numerator units.
        p=arr(p,tuple(F(int(k),10000) for k in r.integers(-19,20,2)))
        q=X
        if i in (0,2,4):q=shape(tmax*(1 if i!=2 else -1))
        if i>=5 and i<25 and (i-5) in (4,13):q=shape(-tmax/2)
        if narrow and y==H and (x==-H or x==F(9,2)):
            p=arr(p,(narrow if x==-H else -narrow,F(0)))
        P.append((p,q))
    anchor=lambda w:(3+F(1,10000)+w[0]-2,3+F(1,10000)+w[1]-2)
    old_deviation=max(abs(d) for (a,u),b in zip(P[25:],A+B) for d in sub(a,anchor(b)))
    post_deviation=max(abs(d) for (a,u),b in zip(P[:5],hs) for d in sub(a,anchor(b)))
    return P,list(map(anchor,L+V)),old_deviation,post_deviation

CASES=[
(F(1,3),F(1009,1000),F(1011,1000),F(1,280),310,0),
(F(1,2),F(1008,1000),F(1012,1000),F(1,300),522,0),
(F(2,3),F(1010,1000),F(1008,1000),F(1,250),1200,0),
(F(2,5),F(1009,1000),F(1010,1000),F(1,220),101,0),
(F(3,5),F(1013,1000),F(1017,1000),F(1,180),909,0),
(F(7,12),F(1020,1000),F(1011,1000),F(1,145),914,0),
(F(1,2),F(1008,1000),F(1012,1000),F(1,300),522,F(1,25)),
(F(1,2),F(1011,1000),F(1011,1000),F(1,220),42,F(1,15))]
def arows(S):
    return np.array([(float(x),float(y),math.atan2(float(u[1]),float(u[0]))) for (x,y),u in S])
def jsonable(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,(list,tuple)):return [jsonable(a) for a in v]
    if isinstance(v,dict):return {k:jsonable(w) for k,w in v.items()}
    return v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);o=p.parse_args();d=o.d
    def sha(v):return hashlib.sha256(Path(v).read_bytes()).hexdigest()
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    results=[];C=[]
    for i,s in enumerate(CASES):
        P,N,dold,dpost=controls(s);B=box(P);lo,hi=B
        v=min(sep(Q,R) for Q,R in itertools.combinations(P,2))
        if v<G:
            results.append(dict(index=i,state='invalid_donor_not_replaced',params=s,min_donor_sat=v))
            continue
        O=P[:25];V=inlet_certificate(P);F2=robust_recut(N,O,B)
        plain=correspondence(arows(P),origin=(1.0001,1.0001),alpha=s[0],spacing=1.0,
                            pose_tolerance=1.e-7,require_collar=True)
        assert plain is None
        row=dict(index=i,params=s,old=P,old_min_sat=v,old_bbox=B,old_inlet_certificate=V,nom=N,
                 old_center_deviation=dold,held_post_center_deviation=dpost,
                 non_axis_held=sum(u!=X for a,u in O),
                 max_held_angle_deg=max(abs(math.degrees(math.atan2(float(u[1]),float(u[0])))) for a,u in O),
                 stencil_rejected=True,recut=F2)
        if s[-1]:
            row['bearing_free_row_gate']=row_impossibility(O,N,B)
            assert row['bearing_free_row_gate']['proved']
        if F2['status']=='physical_candidate':
            J=O+[(p,X) for p in F2['centers']]
            assert box(J)==B and len(J)==len(P)+1
            r=min(sep(Q,R) for Q,R in itertools.combinations(J,2))
            assert r>=G
            gate=V['complete'] and dold<=RAD and dpost<=RAD
            row.update(new=J,new_min_sat=r,meets_all_gates=gate)
            if gate:C.append((i,r,P,J,B,F2['needed']))
        results.append(row)
        print(i, 'narrow', s[-1], F2['status'],float(F2.get('needed', F2.get('overrun',0))),V['complete'],flush=True)
    physical=[]
    for i,g,P,Q,(lo,hi),T in C:
        L=float(max(y-x for x,y in zip(lo,hi)))+1.e-5
        pair=dict(index=i)
        for name,S in (('unchanged',P),('recut',Q)):
            U=arows(S);U[:,:2]-=np.array(lo,float)-4.e-6
            dd=d/'controls'/str(i)/name;dd.mkdir(exist_ok=True,parents=True)
            a=validate(dd,U,len(U),L)
            pair[name]=dict(file=str((dd/a['file']).relative_to(d)),bound=L,**v20_audit(dd/a['file'],L))
        assert pair['unchanged']['side']==pair['recut']['side']
        physical.append(pair)
    D=dict(baseline=BASE,notebook=V20,max_center_budget=RAD,rows=results,physical=physical,
           gates_passed=len(C),inlet_definition='no extra unit of any bearing retaining predecessor bounding square side')
    (d/'receipt.json').write_text(json.dumps(jsonable(D),indent=2)+'\n')
    print(Counter(r.get('recut',{}).get('status',r.get('state')) for r in results),'gates',len(C),flush=True)

if __name__=='__main__':main()
