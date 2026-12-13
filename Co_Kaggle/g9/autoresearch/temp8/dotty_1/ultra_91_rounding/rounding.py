"""n91 inradius-preserving rounding as a geometric diagnostic, not a fitter."""
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
import mpmath as mp
mp.mp.dps=58
from scipy.optimize import brentq
from ..ultra_318.strike import V20
SRC=Path(__file__).parent / 'inputs' / 'near_miss_91.csv'
GROUP=Path(__file__).parent / 'inputs' / 'geometry_report.json'
PIN='40b3a6084dd02b3d3f3aab1da863ac157220aae256878f0d93e83bd76a437f69'
BOUND=10.00000401
GOALS=(9.99995,9.98)
MOTION=(0.,.020)
TAU=.10
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def lo(v,p=10):return math.floor(v*10**p-1.e-6)/10**p
def hi(v,p=10):return math.ceil(v*10**p+1.e-6)/10**p
def qty(x):return np.cos(x)+abs(np.sin(x))

def plat(P,g,r0,m,tau):
    x=P[g,0];t=abs(P[g,2])+tau
    S=(.5-r0)*np.cos(t)-.5*np.sin(t)
    return min((S[i]+S[j]-abs(x[i]-x[j])-2*m,(g[i],g[j])) for i,j in itertools.combinations(range(10),2))

def flat_floor(P,g,m,tau):
    x=P[g,0];t=abs(P[g,2])+tau
    A=.5*(np.cos(t)-np.sin(t));B=np.cos(t)
    z,p=min(((A[i]+A[j]-abs(x[i]-x[j])-2*m)/(B[i]+B[j]),[g[i],g[j]])
            for i,j in itertools.combinations(range(10),2))
    return {'lower_r':lo(z), 'upper_geometric_threshold':hi(z), 'active_pair':p}

def disk_x(P,g,m):
    dx=np.abs(np.diff(P[g,0]))+2*m
    return 1+np.sqrt(np.maximum(0,1-dx**2)).sum()

def pitch(P,g,r,m):
    dx=np.abs(np.diff(P[g,0]))+2*m
    q=qty(P[g,2]);a0=(1/q[1:]+1/q[:-1])*.5
    a=(1-2*r)*a0; b=np.maximum(dx-a,0.)
    # An inscribed axis-oriented rounded envelope of the true exclusion
    # shape, plus the always present unit exclusion disk.
    z=np.where(b<=2*r,a+np.sqrt(np.maximum(0,(2*r)**2-b**2)),0.)
    x=np.maximum(np.sqrt(np.maximum(0,1-dx**2)),z)
    h0=(1-2*r)*.5*(q[0]+q[-1])+2*r
    return h0+x.sum()

def feature(P,i,j):
    # Near-parallel angles can leave a facet around 1e-10 of the
    # tangent origin. Do not divide subtraction-rounded binary floats.
    v=lambda a:(mp.cos(a),mp.sin(a))
    dot=lambda a,b:sum(x*y for x,y in zip(a,b))
    d=tuple(P[j][k]-P[i][k] for k in (0,1));C=[]
    for z,o in [(i,j),(j,i)]:
      for q in (0,1):
        a=P[z][2]+q*mp.pi/2;b=P[o][2]
        n=v(a);si=1 if dot(n,d)>0 else -1;n=[u*si for u in n]
        t=(-n[1],n[0]);f=dot(n,d)-(1+abs(mp.cos(P[z][2]-b))+abs(mp.sin(P[z][2]-b)))/2
        u,w=v(b);A=[(u,w),(-w,u)]
        mid=sum(mp.sign(dot(A0,n))*dot(A0,t) for A0 in A)/2
        l,h=mid-mp.mpf('.5'),mid+mp.mpf('.5')
        y=dot(t,d)
        if f>0 and l<y<h:
            r=(1-(y/h if y>=0 else y/l))/2
            C.append((r,z,q,si,y,l,h,f))
    assert C,(i,j)
    r,o,q,s,v,l,h,f=max(C)
    return dict(i=i,j=j,owner=o,q=q,sgn=s,exit_radius=float(r),b=float(v),lo=float(l),hi=float(h),hard_clearance=float(f))

def near_incidents(P,G,r):
    a=set.union(*(set(g) for g in G));Z=[]
    for i,j in itertools.combinations(range(len(P)),2):
        if (i in a)==(j in a):continue
        d=P[j,:2]-P[i,:2];h=.5*(1+qty(P[i,2]-P[j,2]))
        D=[]
        for o in (i,j):
            for q in (0,1):
                v=P[o,2]+q*math.pi/2;n=np.array([math.cos(v),math.sin(v)])
                D.append((float(abs(n@d)-h),o,q,1 if n@d>0 else -1))
        gap,o,q,sgn=max(D)
        if gap<.001:
            Z.append(dict(i=i,j=j,slack=gap,owner=o,q=q,sgn=sgn,
                          round_relief=float(r*(qty(P[i,2]-P[j,2])-1)),
                          equal_area_relief=float((1-math.sqrt(1-(4-math.pi)*r*r))*h)))
    return sorted(Z,key=lambda x:(-x['round_relief'], x['i'],x['j']))

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    assert sha(SRC)==PIN and sha('autoresearch/common/official_v20.ipynb')==V20
    raw=[[z[k] for k in ('x','y','angle')] for z in csv.DictReader(open(SRC))]
    M=[list(map(mp.mpf,row)) for row in raw];P=np.array(raw,float)
    C=json.loads(GROUP.read_bytes())['benchmark']
    assert C['sha']==PIN and C['core_counts']==[5,0]
    G=[sorted(a[1],key=lambda i:P[i,1]) for a in C['groups']]
    assert len(set.union(*(set(g) for g in G)))==50
    rA=[hi(math.sqrt((1-(L/BOUND)**2)/(4-math.pi)),10) for L in GOALS]
    J=[]
    for g in G:
        K=[]
        for m,L in itertools.product(MOTION,GOALS):
            z=pitch(P,g,.5,m)
            t=(round(lo(brentq(lambda r:pitch(P,g,r,m)-L,0,.5),8)-1.e-8,8)
               if z<=L else None)
            v=pitch(P,g,t if t is not None else .5,m)
            assert v>L
            K.append(dict(m=m,target=L,floor_radius=t,necessary_side_at_floor=v,
                          disk_side_floor=lo(z)))
        Z=disk_x(P,g,0)
        dm=round(lo(brentq(lambda m:disk_x(P,g,m)-GOALS[1],0,.49),8)-1.e-8,8) if Z>GOALS[1] else 0
        assert dm==0 or disk_x(P,g,dm)>GOALS[1]
        mrows=[]
        for r in [0.,rA[1],.2,.35,.4,.45,.5]:
            x=max(0,lo(plat(P,g,r,0,TAU)[0]/2))
            mrows.append(dict(r=r,plateau_motion_floor=x,
                              combined_motion_floor=max(x,dm)))
        J.append(dict(labels=g,flat=[dict(m=m,tau=t,**flat_floor(P,g,m,t)) for m,t in itertools.product(MOTION,[0.,TAU])],
                      pitch=K,features=[feature(M,i,j) for i,j in zip(g[:-1],g[1:])],
                      disk_x_motion_floor=dm,movement_curve=mrows))
    inc=near_incidents(P,G,rA[1])
    out=dict(source_sha=PIN,group_sha=sha(GROUP),official_sha=V20,source_width_outer=BOUND,
             goals=GOALS,match_area_radii=rA,groups=J,incident_near_pairs=inc,
             paper='https://arxiv.org/html/2610.14463v1')
    (d/'rounding.json').write_text(json.dumps(out,indent=2)+'\n')
    print('matched area r',rA,'incidents >.01',sum(z['round_relief']>.01 for z in inc),flush=True)
    for z in J:
        print(z['labels'][0],z['flat'][-1]['lower_r'],z['pitch'][1],z['disk_x_motion_floor'],
              min(q['exit_radius'] for q in z['features']),flush=True)
if __name__=='__main__':main()
