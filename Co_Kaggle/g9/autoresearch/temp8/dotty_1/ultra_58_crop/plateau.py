"""Different equal-count crop registrations for an owned rigid orientation."""
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from .crop import PAD,prep,rotate,reconstruct
from .overlay import raw,exact_selections,NB
from ..ultra_115_mobile_aperture.mobile import clique
from ..ultra_190_y.aperture import Aperture
from ..ultra_318.strike import verts,hv,intra,validate

def subsets(P,L,target):
    h=hv(P);x,y=P[:,:2].T
    X=x+h-L+PAD;U=x-h-PAD
    Y=y+h-L+PAD;V=y-h-PAD
    sy=np.argsort(Y)
    bag=set()
    # The lower-left corner can be chosen at an event start in each
    # dimension by taking maxima over any feasible selected subset.
    for a in np.unique(X):
        ok=(X<=a+1e-10)&(U>=a-1e-10)
        if int(ok.sum())<target:continue
        ix=sy[ok[sy]]
        cand=Y[ix]
        d=V[ix]
        j=np.searchsorted(np.sort(d),cand-1e-10,side='left')
        i=np.searchsorted(cand,cand+1e-10,side='right')
        for k in np.flatnonzero(i-j>=target):
            keep=ix[(cand<=cand[k]+1e-10)&(d>=cand[k]-1e-10)]
            if len(keep)!=target:continue
            t=tuple(np.sort(keep))
            if t not in bag:
                bag.add(t);yield P[np.array(t)]

def normalize(P,L):
    Q=P.copy();V=verts(Q).reshape(-1,2)
    Q[:,:2]-=.5*(V.max(axis=0)+V.min(axis=0));Q[:,:2]*=1+1.25e-7
    Q[:,:2]+=L/2
    assert intra(Q)>2e-8
    return Q

def lens(P,L):
    V=verts(P).reshape(-1,2);w=np.maximum(np.array([L-V.max(axis=0),V.min(axis=0)]),0.)
    # Shape-sensitive deterministic rank, not a purported upper bound.
    x=np.arange(.5,L-.5,.14);Q=np.array(list(itertools.product(x,x)))
    # Columnwise inradius clearance crude score for dense first pass.
    D=np.linalg.norm(P[None,:,:2]-Q[:,None,:],axis=2).min(axis=1)
    return float(np.sort(D)[-12:].mean()+1.35*w.max())

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();out=args.run
    D=prep(out,1000);R=json.loads((out/'report.json').read_text())
    ov=Aperture();result=[]
    try:
        for record in R['records']:
            L=record['width'];n=record['n_best'];choices=[]
            for row in record['ranked'][:18]:
                if row[4]!=n:continue
                P=rotate(D[row[0]],row[7])
                for j,Q in enumerate(subsets(P,L,n)):
                    F=normalize(Q,L)
                    if np.ptp(verts(F).reshape(-1,2),axis=0).max()>L-1e-7:continue
                    choices.append((lens(F,L),row[0],j,F))
            seen=set();rows=[];best=n
            for _,label,j,P in sorted(choices,key=lambda a:-a[0]):
                S=np.round(P[np.lexsort((P[:,1],P[:,0]))],5)
                h=hashlib.sha256(S.tobytes()).hexdigest()
                if h in seen:continue
                seen.add(h)
                V=verts(P).reshape(-1,2)
                w=np.maximum(np.array([L-V.max(axis=0),V.min(axis=0)]),0.)
                B,_,_=raw(ov,P,L,w,bin_mode=True)
                C,edges=clique(B,NB);cap=len(P)+len(C)
                H=P
                if cap>n:
                    _,Z,_=raw(ov,P,L,w,bin_mode=False)
                    H=exact_selections(P,Z,L)
                m=dict(donor=label,subset=j,upper=cap,actual=len(H),options=len(B),free_translation=w.tolist())
                if len(H)>best:
                    best=len(H);m['witness']=validate(out,H,len(H),L)
                rows.append(m)
                if len(rows)>=24 or best>=58:break
            print(L,'n',n,'possible subsets',len(choices),'tested',len(rows),
                  'best',best,'upper',max(r['upper'] for r in rows),flush=True)
            result.append(dict(width=L,core_count=n,registered=len(choices),unique_selected=len(rows),
                               best=best,records=rows))
            (out/'plateau.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:ov.close()

if __name__=='__main__':main()
