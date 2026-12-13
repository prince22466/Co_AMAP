"""Global arbitrary-upright refill bound around independently mobile owned tilted cores."""
from argparse import ArgumentParser
import itertools,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from autoresearch.common.geometry import groups,bounds
from autoresearch.common.score_official import file_hash
from ..n318_campaign.projection import PIN

def chord(P,X,axis,side):
    a=P[:,2]; c=np.abs(np.cos(a));s=np.abs(np.sin(a))
    h=.5*side*(c+s)
    return np.minimum(np.maximum(0,(h[None,:]-np.abs(X[:,None]-P[:,axis][None,:]))/(c*s)[None,:]),
                          (side/np.maximum(c,s))[None,:]).sum(axis=1)

def supply(P,X,Y,L,side,ceiling=None):
    # Band width floors favorable to candidate; any axis square requires one
    # interior crossing on each coordinate axis since each line gap is <1.
    cx,cy=[np.floor((L if ceiling is None else ceiling)-chord(P,Q,ax,side)+2e-6).astype(int) for ax,Q in enumerate((X,Y))]
    d=np.array(list(itertools.product(X,Y)))[:,None,:]-P[None,:,:2]
    c,s=np.cos(P[:,2]),np.sin(P[:,2])
    local=np.maximum(abs(d[:,:,0]*c+d[:,:,1]*s),abs(-d[:,:,0]*s+d[:,:,1]*c))
    free=~np.any(local<.5*side-7e-7,axis=1).reshape(len(X),len(Y))
    h,k=len(X),len(Y); T=h+k+1
    A=np.zeros((T+1,T+1),dtype=np.int32)
    assert min(np.r_[cx,cy])>=0
    assert max(np.diff(np.r_[0.,X,L]))<1 and max(np.diff(np.r_[0.,Y,L]))<1
    A[0,1:h+1]=cx;A[1:h+1,h+1:T]=free;A[h+1:T,T]=cy
    r=maximum_flow(csr_array(A),0,T)
    re=A-r.flow.toarray();reach={0}; Q=[0]
    while Q:
        for i in np.flatnonzero(re[Q.pop()]>0):
            if i not in reach:reach.add(i);Q.append(i)
    I=np.array([i in reach for i in range(1,h+1)]);J=np.array([i in reach for i in range(h+1,T)])
    cut=int(cx[~I].sum()+cy[J].sum()+free[I][:,~J].sum())
    assert cut==r.flow_value
    return dict(cap=cut,markers=int(free.sum()),strikes=[X.tolist(),Y.tolist()],
                mask_left=I.astype(int).tolist(),mask_right=J.astype(int).tolist(),line_caps=[cx.tolist(),cy.tolist()])

def phase(L,shift,direction):
    # Split the total shortfall 14-L among 14 positive gaps. The two
    # envelopes close adjoining grid phases without presuming a centered grid.
    delta=14-L
    weights=np.full(14,1e-4)
    if direction=='left':weights[0]+=shift;weights[-1]+=1-shift
    if direction=='middle':weights[6]+=shift;weights[7]+=1-shift
    if direction=='ramp':weights+=np.linspace(shift,1-shift,14)
    d=np.cumsum(1-delta*weights/weights.sum())
    assert abs(d[-1]-L)<2e-12
    return d[:-1]

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("--top-band",action="store_true");z=a.parse_args()
    assert file_hash(z.baseline)==PIN
    rr=[]
    for n,p in groups(z.baseline):
        if n>183:break
        if n not in (176,180,181,182,183):continue
        P=np.array(p,float);x,y,X,Y=bounds(P)
        P[:,:2]-=[(x+X)/2,(y+Y)/2]
        t=np.abs((P[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
        P=P[t>np.deg2rad(.1)]
        for L in ((13.99995,) if z.top_band else (13.99995,13.992)):
            own=P.copy()
            own[:,:2]+=L/2
            bank=[phase(L,k,f) for k,f in itertools.product((.01,.25,.5,.75,.99),('left','middle','ramp'))]
            for d,e in ((0.,0.),(.005,.003),(.015,.01),(.03,.022)):
                # projection of old inner half-side into ANY new axis is
                # at most side/2 * (1+e), center uncertainty adds sqrt(2)d.
                side=(1-2*math.sqrt(2)*d)/(1+e)-5e-8
                if z.top_band:
                    side-=2*math.sqrt(2)*.000075+1e-8
                tests=[supply(own,X,Y,L,side,ceiling=14. if z.top_band else None) for X,Y in itertools.product(bank,repeat=2)]
                r=min(tests,key=lambda x:x['cap'])
                rr.append(dict(donor=n,L=L,retained=len(own),centre_each=d,angle_rad=e,side=side,
                               tested=len(tests),count_upper=len(own)+r['cap'],best=r))
    print(json.dumps(dict(**({'cap_chord_at':14.,'valid_interval':'[13.99995,14)'} if z.top_band else {}),baseline_sha256=PIN,scope="Require retention of every listed donor tile above folded .1 degree, centered as declared, with bounded independent motions. Every other tile upright and arbitrarily placed. No bound on unrelated or all-tilted alternatives.",results=rr),indent=2))
if __name__=="__main__":main()
