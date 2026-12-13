"""Small-control calibration of edge-glued occupied four-bar linkages.

Each link is an analytic unit-square group, not a row position sampled from a
pose bank. Form the four closed seam edges from two circle intersections.
"""
import argparse, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from autoresearch.common.geometry import side,bounds
from ..ultra_exchange.multi_exchange import gate

V20_SHA='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
PAD=8e-8

def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def span(p):return side(bounds(p))
def unit(a):return a/np.linalg.norm(a)

def hinges(link,diagonal):
    a,b,c,d=map(float,link)
    if not max(abs(a-b),abs(c-d)) < diagonal < min(a+b,c+d):return None
    h=[]
    for p,q,sgn in ((a,b,-1),(d,c,1)):
        z=(p*p-q*q)/(2*diagonal)
        ht=math.sqrt(max(0.,p*p-(z+diagonal*.5)**2))
        h.append((z,sgn*ht))
    out=np.array([(-diagonal/2,0),h[0],(diagonal/2,0),h[1]])
    e=np.roll(out,-1,axis=0)-out
    if np.min(cross(e,np.roll(e,-1,axis=0)))<=1e-10:return None
    np.testing.assert_allclose(np.linalg.norm(e,axis=1),link,atol=2e-12,rtol=0.)
    return out

def seam(p):
    e=np.roll(p,-1,axis=0)-p
    u=e/np.linalg.norm(e,axis=1)[:,None]
    n=np.c_[u[:,1],-u[:,0]]
    b=np.sum(n*p,axis=1)
    return u,n,b

def tiles(link,p,contours=None,pad=PAD):
    e,n,b=seam(p);out=[]
    for i,k in enumerate(link):
        k=int(k)
        assert k==link[i]
        # All guards are outward. In local coordinates each hinge edge point
        # is at least pad from the strip; each unit tile lies strictly in
        # the same angular wedge as its guard-free ideal square.
        pitch=1
        a=math.atan2(e[i,1],e[i,0])
        grid=[(j,0) for j in range(k)]
        if contours is not None:
            grid.extend(contours[i])
        for j,h in grid:
            if not (0<=j<k and h>=0):raise ValueError((i,j,h))
            ctr=p[i]+e[i]*(j+.5)*pitch+n[i]*(.5+h+pad)
            out.append(np.r_[ctr,a])
    q=np.array(out)
    # Along a link we let the exact decimal guard arise by a small uniform
    # scaling of all centers, not by stretching link length.
    return q

def convex_pack(link,p,inside=(),contours=None):
    raw=tiles(link,p,contours)
    raw=np.r_[raw,np.asarray(inside).reshape(-1,3)]
    raw[:,:2]*=1+1.8e-7
    return raw

def fit(p,theta):
    _,n,b=seam(p)
    u=np.array([math.cos(theta),math.sin(theta)])
    v=np.array([-u[1],u[0]])
    h=.5*(abs(n@u)+abs(n@v))
    r=linprog(np.array([0.,0.,-1]),A_ub=np.c_[n,h],b_ub=b,bounds=[(None,None),(None,None),(0,None)],method='highs')
    return None if not r.success else (r.x[:2],r.x[2])

def split_cap(ctr,theta,scale,turn=.0025):
    """Split an oversize square into 4 independently tilted unit tiles."""
    if scale is None or scale*.5<=math.cos(turn)+math.sin(turn)+2e-6:return []
    u=np.array([math.cos(theta),math.sin(theta)])
    v=np.array([-u[1],u[0]])
    return [np.r_[ctr+scale*.25*(i*u+j*v),theta+i*j*turn] for i,j in itertools.product((-1,1),repeat=2)]

def closed_width_path(link,lo,hi,ns=301):
    """Guarded square bound for these equal-pair left/right symmetric 4-bars."""
    a,b,c,d=link
    assert a==b and c==d
    m=max(.5,hi/(4*math.sqrt(a*a-hi*hi/4)),hi/(4*math.sqrt(c*c-hi*hi/4)))
    lipschitz=2*m*(1+2*(1+PAD)/min(link))*(1+1.8e-7)
    samples=[span(convex_pack(link,hinges(link,x))) for x in np.linspace(lo,hi,ns)]
    jump=.5*(hi-lo)/(ns-1)
    return dict(samples=ns,max_sample=max(samples),box_upper=max(samples)+lipschitz*jump+1e-10,
                metric_lipschitz=lipschitz)

def symmetric_scale(p,bearing):
    half_d=p[2,0]
    hb=-p[1,1];hd=p[3,1]
    if abs(bearing-math.pi/4)<1e-12:
        A=max(1.,hb/half_d)/math.sqrt(2);B=max(1.,hd/half_d)/math.sqrt(2)
    elif abs(bearing)<1e-12:
        A=(1.+hb/half_d)*.5;B=(1.+hd/half_d)*.5
    else: raise ValueError(bearing)
    s=(hb+hd)/(A+B)
    return np.array([0.,A*s-hb]),s

def post(q,theta):
    r=q.copy()
    R=np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])
    r[:,:2]=q[:,:2]@R
    # Packing orientation is periodic, so keep values near zero.
    r[:,2]=(q[:,2]+theta+math.pi/4)%(math.pi/2)-math.pi/4
    return r

def cert(q,path):
    g=gate(path,len(q),[tuple(repr(float(t)) for t in s) for s in q])
    v=[g[r][2] for r in ('raw','python','pandas')]
    if not all(s is not None for s in v):raise AssertionError((path,g))
    return dict(n=len(q),width=max(map(float,v)),routes=g)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()!=V20_SHA:raise AssertionError('local v20 changed')
    records=[]
    for idx,link in enumerate([(2,2,2,2),(2,2,3,3),(2,2,4,4)]):
        # Flip between two distinct hinge placements.
        dc,do=(.94,2.52) if idx==0 else (.94,2.92)
        p0=hinges(link,dc);p1=hinges(link,do)
        # Diagonal-direction slab excludes any full unit square when closed.
        # Also sample the tractable convex linkage path.
        sw=np.ptp(p0[:,0]);assert sw<1
        best=max([(fit(p1,t)[1],t,fit(p1,t)[0]) for t in [0.,.137,.329,-.211,math.pi/4]],key=lambda z:z[0])
        scale,theta,ctr=best
        assert scale>1.01
        start=cert(convex_pack(link,p0),args.out/f'control{idx}_closed.csv')
        opened=cert(convex_pack(link,p1,[np.r_[ctr,theta]]),args.out/f'control{idx}_open.csv')
        analytic_ctr,analytic_scale=symmetric_scale(p1,theta)
        np.testing.assert_allclose(analytic_ctr,ctr,atol=2e-10)
        np.testing.assert_allclose(analytic_scale,scale,atol=2e-10)
        cap=split_cap(analytic_ctr,theta,scale-1e-5)
        filled=None if not cap else cert(convex_pack(link,p1,cap),args.out/f'control{idx}_split.csv')
        path=closed_width_path(link,dc,do)
        # Constructible intermediate points. Closed shape cannot host a full
        # unit square at any angle, but the center track admits a smaller tile.
        low=[]
        for d in np.linspace(dc,do,41):
            p=hinges(link,d)
            assert p is not None
            c,s=fit(p,theta)
            low.append([float(d),float(s)])
        records.append(dict(links=link,closed_diag=dc,open_diag=do,closed_slab=sw,open_max_scale=scale,
            open_angle=theta,control_width=path['box_upper'],path=path,start=start,opened=opened,filled=filled,samples=low))
    (args.out/'calibration.json').write_text(json.dumps(records,indent=2)+'\n')
    for r in records:print(r['links'],r['closed_slab'],r['open_max_scale'],r['start']['width'],r['opened']['width'])
if __name__=='__main__':main()
