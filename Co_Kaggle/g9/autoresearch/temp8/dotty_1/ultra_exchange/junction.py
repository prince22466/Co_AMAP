"""Joint intervention for the three blocking nearly-axis chains in the mixed n=72 near miss."""
import argparse
import json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..chain_certificate import diagnostic
from ..contact_slope import normalize,solve
from . import multi_exchange as work
from .search_clique import choose
S=Path(__file__).parent
def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    a=parser.parse_args()
    N=72;L=8.99975
    p=np.asarray(dict(groups(a.input))[72],float)
    record=dict(source='n72_clique/best_72.csv',L=L,records=[],baseline_bound=diagnostic(p,9,9,.004,.004)[0])
    path=a.out;path.mkdir(parents=True,exist_ok=True)
    best=9.000000402070585
    for target_spread in (6,10,14):
        for matched in ('join','opposite'):
            for t in range(2):
                xx=(8.25,8.52)[t];yy=(.75,1.10)[t]
                pivot=np.array([xx,yy]) if matched=='join' else np.array([L-xx,L-yy])
                ix=np.argsort(np.linalg.norm(p[:,:2]-pivot,axis=1))[:target_spread]
                patch=p[ix].copy();fixed=np.delete(p,ix,axis=0)
                for tau in (.018,.075):
                    pp,loss=work.make_pool(fixed,patch,pivot,L,tau,1810+t)
                    q,state=choose(pp,loss,tau,target_spread,.1)
                    rec=dict(k=target_spread,where=matched,seed=t,tau=tau,graph=state)
                    record['records'].append(rec)
                    if q is None or len(q)<target_spread:continue
                    rows,sc,stages=work.release(np.r_[fixed,q],L)
                    if not sc:continue
                    rec.update(side=sc,stage=stages)
                    if rows is not None:
                        q1,W=normalize(np.array(rows,float))
                        q1,W,delta=solve(q1,W,True,12)
                        rows1,s1=work.check(q1)
                        if s1 is not None and s1<sc:
                            rows,sc=rows1,s1
                            rec.update(refined=s1,lp_contacts=delta)
                    rec.update(lower=diagnostic(np.array(rows,float),9,9,.004,.004)[0])
                    ang=abs(np.sin(np.array(rows,float)[:,2]*2))
                    rec['turned']=int((ang>.01).sum())
                    print(matched,target_spread,t,tau,sc,rec['lower'],flush=True)
                    if sc<best:
                        best=sc;record['best']=work.gate(path/'best.csv',N,rows)
                    (path/'receipt.json').write_text(json.dumps(record,indent=2))
    print('best',best)
    (path/'receipt.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':run()
