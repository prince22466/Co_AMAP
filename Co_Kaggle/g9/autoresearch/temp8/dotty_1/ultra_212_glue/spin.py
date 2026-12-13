"""Guarded continuous rigid spins of the same interleaving modules."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..ultra_190_y.aperture import Aperture
from .glue import (LARGE,BASE,V20,NB,around,coupled,reentry,
                                         feasible_placement,axes,validate,verts,shifted_boxes)

def rotation_guard(P,g,tau):
    m=int(g.max()+1)
    o=np.array([P[g==j,:2].mean(axis=0) for j in range(m)])
    # Sub-square points move at most R*angle under inverse rotation
    # around the same centroid. This therefore certifies containment
    # of an eroded old tile and weak bounds on the true physical walls.
    r=np.linalg.norm(P[:,:2]-o[g],axis=1)+np.sqrt(.5)
    return r*tau

def turn(P,g,deltas):
    Q=P.copy();m=int(g.max()+1)
    for i in range(m):
        mask=g==i;o=P[mask,:2].mean(axis=0)
        Q[mask,:2]=(P[mask,:2]-o)@axes(deltas[i])+o
        Q[mask,2]+=deltas[i]
    return Q

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    b=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    report=json.loads((args.primary/'report.json').read_text());n=report['n'];W=report['width']
    P=around(np.asarray(dict(groups(b))[n],float),W)
    ans=dict(official=V20,baseline=BASE,n=n,width=W,records=[])
    rows=[r for r in report['records'] if r['radius']==.50]
    chosen=[]
    for l in ('woven','offset','oblique','L_tilt'):
        row=sorted([r for r in rows if r['geometry'].startswith(l)],
                   key=lambda x:(-x['cap'],-x['coupled']['iterations'][-1]['max_motion']))[:2]
        chosen.extend(row)
    ov=Aperture()
    try:
        for r in chosen:
            for a0 in (.15,.30):
                tau=np.deg2rad(a0);g=np.asarray(r['labels'],int);m=int(g.max()+1)
                S=rotation_guard(P,g,tau)
                lo,hi,A,b,x=coupled(ov,P,g,W,.50,rotation_guard=S)
                n0,B,f=reentry(ov,P,g,W,lo,hi,rotation_guard=S)
                y=dict(geometry=r['geometry'],degrees=a0,capacity=n0,maximum_spin_clearance=float(max(S)),
                       extrema=x['iterations'][-1]['max_motion'],aperture=f)
                if n0:
                    # Shape verification on just a few declared rigid spin
                    # patterns is a lower test, not the continuous upper.
                    for d in (.70,-.70):
                        delta=d*tau*((-1.)**np.arange(m))
                        Q=turn(P,g,delta)
                        # Rebuild relative geometry in the turned physical
                        # orientations. No need to assume old cut bounds.
                        try:
                            u,v,A0,b0,_=coupled(ov,Q,g,W,.50)
                        except (RuntimeError,AssertionError) as e:
                            y.setdefault('attempts',[]).append(str(e).splitlines()[0][:110]);continue
                        k,B0,_=reentry(ov,Q,g,W,u,v)
                        if not k:continue
                        for q in B0[:2]:
                            theta=(q[0]+.5)*np.pi/(2*NB)
                            M,msg=feasible_placement(Q,g,W,u,v,A0,b0,theta,q[1:])
                            y.setdefault('attempts',[]).append(msg)
                            if M is not None:
                                key=out/f'{r["geometry"]}_{a0}';key.mkdir(exist_ok=True)
                                y['witness']=validate(key,M,len(M),W);break
                        if 'witness' in y:break
                ans['records'].append(y)
                (out/'report.json').write_text(json.dumps(ans,separators=(',',':'))+'\n')
                print(r['geometry'],a0,n0,y.get('attempts'),flush=True)
                if 'witness' in y:return
    finally:ov.close()

if __name__=='__main__':main()
