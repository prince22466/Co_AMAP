"""Full arbitrary-bearing replacement of the terminal fillers of the best L-elbows."""
import argparse,hashlib,itertools,json
from pathlib import Path
import numpy as np
from .elbow import (L,V20,construct,bank,verts,validate)
from ..ultra_58_crop.overlay import (Aperture,NB,raw,exact_selections)
from ..ultra_115_mobile_aperture.mobile import clique

def key(r):return str([r['bands'],r['phase'],r['hand']])

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    R=json.loads((args.primary/'report.json').read_text())
    S={key(r):(r,A,B,C,direct,clips) for r,A,B,C,direct,clips in construct(L)}
    top=[(i,row) for i,row in enumerate(R['matches']) if row['actual']['shared_elbow']>=238]
    ov=Aperture();z=dict(official=V20,width=L,records=[],best=None)
    try:
        for i,r in top:
            D,A,B,C,direct,profiles=S[key(r)]
            for j,P in enumerate(profiles):
                y=bank(P,L,*D['anchor'],9961242+9*i+j,tries=40)
                if len(y)<238:continue
                U=[('fixed238',y,None),('ends_fully_released',P,None)]
                # Single paid terminal relief: only outermost angled
                # ends or elbow positions, never cut the axis core.
                X=P[len(C):,:2]
                f=np.r_[np.argsort(X[:,0])[:2],np.argsort(X[:,1])[:2],
                         np.argsort(np.sum(X,axis=1))[-2:]]
                for k in np.unique(f):
                    U.append(('end_relief',np.delete(P,k+len(C),axis=0),int(k+len(C))))
                # One predeclared all-end check on each observed best.
                # Select six explicit small terminal relieves overall.
                for label,p,k in U:
                    if label=='end_relief' and i!=top[0][0]:continue
                    V=verts(p).reshape(-1,2)
                    W=np.maximum(np.array([L-V.max(axis=0),V.min(axis=0)]),0.)
                    Q,_,_=raw(ov,p,L,W,True)
                    zz,edges=clique(Q,NB)
                    cap=len(p)+len(zz)
                    check=dict(match=i,clip=j,mode=label,removed=k,core=len(p),cap=cap,
                               cell_options=len(Q),edges=edges,directional_slack=W.tolist())
                    H=p
                    if cap>len(p) and cap>=239:
                        _,Q,_=raw(ov,p,L,W,False)
                        H=exact_selections(p,Q,L,limit=350)
                        check['sampled_sites']=len(Q)
                    check['physical']=len(H)
                    if z['best'] is None or len(H)>z['best']['n']:
                        q=out/f'{i}_{j}_{label}';q.mkdir(exist_ok=True)
                        v=validate(q,H,len(H),L);v['path']=f'{q.name}/{v["file"]}';z['best']=v
                    z['records'].append(check)
                    print(i,j,label,k,len(p),cap,len(H),flush=True)
                    (out/'report.json').write_text(json.dumps(z,separators=(',',':'))+'\n')
                    if len(H)>=242:return
    finally:ov.close()

if __name__=='__main__':main()
