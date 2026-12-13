"""Known-material two-run control and span-matched variable-length replacements."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups
from .stack import (BASE,V20,STRICT,STRETCH,E,PAD,Aperture,
       axes,center,make_case,open_area,positive)
from ..ultra_318.strike import verts,intra,validate

def unique_runs(P,L):
    near=cKDTree(P[:,:2]);runs={}
    for i,p in enumerate(P):
        for phi in (p[2],p[2]+np.pi/2):
            u=axes(phi)[0];j=i;chain=[i]
            for t in range(1,7):
                x=p[:2]+t*u
                d,j=near.query(x)
                delta=abs((P[j,2]-p[2]+np.pi/4)%(np.pi/2)-np.pi/4)
                if d>.003 or delta>.0015 or int(j) in chain:break
                chain.append(int(j))
                key=tuple(sorted(chain))
                if key not in runs:runs[key]=(phi,near.data[list(key)].mean(axis=0))
    return runs

def span_degrees(window,lengths):
    H=window[2:]-window[:2]
    all_=[]
    for h,l in itertools.product(H,lengths):
        if l<2 or h<1.0 or h>np.hypot(l,1.):continue
        d=np.arctan2(1.,l);r=np.arccos(h/np.hypot(l,1.))
        for t in (d+r,d-r):
            if 1e-4<abs(t)<np.pi/2-1e-4:
                v=np.rad2deg(t)
                all_.extend((v,90-v,-v,90+v))
    return all_

def paired_windows(P,L,maxpatch):
    G=unique_runs(P,L);keys=sorted(G);M={}
    V=verts(P);A=[]
    for i,j in itertools.combinations(range(len(keys)),2):
        a,b=keys[i],keys[j]
        if len(a)+len(b)>10 or set(a)&set(b):continue
        t,x=G[a];u,y=G[b]
        if not (np.linalg.norm(x-y)<3.5):continue
        A0=(t+np.pi/4)%(np.pi/2)-np.pi/4;B0=(u+np.pi/4)%(np.pi/2)-np.pi/4
        if abs(A0-B0)<.09:continue
        a1=P[list(a),:2];b1=P[list(b),:2]
        sep=float(np.linalg.norm(a1[:,None,:]-b1[None,:,:],axis=2).min())
        if sep>1.47:continue
        z=tuple(sorted(a+b))
        if z in M:continue
        core=np.ones(len(P),dtype=bool);core[list(z)]=False
        if np.min(V[core])<E or np.max(V[core])>L-E:continue
        U=V[~core].reshape(-1,2)
        lo=np.maximum(E,U.min(axis=0)-.26);hi=np.minimum(L-E,U.max(axis=0)+.26)
        free=open_area(V,core,lo,hi)
        if free<len(z)+1-E:continue
        seam=float(np.min(abs(np.mean(U,axis=0)[:,None]-np.array([4.25,L-4.25])[None,:])))
        M[z]=dict(ids=z,old=[a,b],lengths=[len(a),len(b)],angles=np.rad2deg([t,u]).tolist(),window=np.r_[lo,hi],
                  measured_free=free,score=min(4.,free-len(z))-.44*abs(len(z)-6)-.20*seam)
    seen=set()
    for z in sorted(M.values(),key=lambda z:-z['score']):
        ids=z['ids']
        if ids in seen:continue
        if any(len(set(ids)^set(r['ids']))<2 for r in A):continue
        seen.add(ids);A.append(z)
        if len(A)==maxpatch:break
    return A,len(G),len(M)

def angles(Z):
    # First two exactly preserved rails; optional bearing variations derived
    # from m cos(t)+sin(t)=observed projection span for each candidate integer m.
    orig=[t%180 for t in Z['angles']]
    phi=span_degrees(Z['window'],range(max(2,min(Z['lengths'])-1),max(Z['lengths'])+2))
    ans=orig+[0.,90.,156.,66.]
    s=np.r_[phi,[theta+eps for theta in orig for eps in (-3.5,-1.4,1.4,3.5)]]
    s=[a%180 for a in s]
    occupied=sorted(s,key=lambda a:min(abs((a-b+90)%180-90) for b in orig))
    for k in occupied:
        if all(abs((k-q+90)%180-90)>.32 for q in ans):ans.append(float(k))
        if len(ans)>=14:break
    return ans

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--patches',type=int,default=10)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    b=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:np.asarray(p,float) for n,p in groups(b) if n in (155,156,157)}
    ov=Aperture();R=dict(official=V20,baseline=BASE,control=positive(out,ov),batches=[])
    try:
        for n,L in ((157,STRICT),(156,STRICT),(155,STRETCH)):
            P=center(D[n],L)
            F,runct,npair=paired_windows(P,L,args.patches)
            S=out/f'{n}_material_control';S.mkdir(exist_ok=True)
            data=dict(n=n,width=L,known_runs=runct,measured_pairs=npair,
                      original=validate(S,P,n,L),profiles=[],best=None)
            R['batches'].append(data)
            for x,z in enumerate(F):
                ix=list(z['ids']);Q=np.delete(P,ix,axis=0);W=z['window'];k=len(ix);A=angles(z)
                U,V,J=make_case(ov,Q,W,A,k+1,158-len(Q))
                info={key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in z.items()}
                info.update(modes=U,support=J,tested_angles=A)
                for mode in ('parallel','mixed'):
                    U[mode]['ideal_total']=len(Q)+U[mode]['ideal_cap']
                    if mode not in V:continue
                    H=np.r_[Q,V[mode]]
                    if intra(H)<2e-8:continue
                    B0=verts(H).reshape(-1,2);side=float(np.ptp(B0,axis=0).max())
                    U[mode]['physical_total']=len(H)
                    if data['best'] is None or len(H)>data['best']['n'] or len(H)==data['best']['n'] and side<data['best']['side']-1e-13:
                        folder=out/f'{n}_{x}_{mode}';folder.mkdir(exist_ok=True)
                        r=validate(folder,H,len(H),L)
                        r.update(patch=x,mode=mode,path=f'{folder.name}/{r["file"]}');data['best']=r
                data['profiles'].append(info)
                print(n,x,z['lengths'],[(m,g.get('ideal_total'),g.get('physical_total')) for m,g in U.items()],flush=True)
                (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
                if data['best'] and data['best']['n']>=158:break
            (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
    finally:ov.close()

if __name__=='__main__':main()
