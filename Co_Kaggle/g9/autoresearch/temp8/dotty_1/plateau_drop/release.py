"""Controlled legal face-junction transfer to the reversed n148 deletion."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from ..ultra_hinged_faces.hardhinge import fixed_and_gates,refine,second
from ..contact_branches.branches import serialization
from .drop import PIN

def clean(x):
    if isinstance(x,list):return [clean(v)for v in x]
    if isinstance(x,dict):return {k:clean(v)for k,v in x.items()if k!='rows'}
    return x
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out;o.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
    rr={n:r for n,r in groups(z.baseline)if n in [147,148]}
    a0=float(verify((147,rr[147]))[2])
    mother=np.array(rr[148],float);S=[]
    for tag,p in [('incumbent',np.asarray(rr[147],float)),('reverse_drop33',np.delete(mother,33,axis=0))]:
        M,B,x,C,Q,H,shape=fixed_and_gates(p,a0,.08,.23,12)
        records=dict(start=tag,base=C,stats=shape,attempts=Q,refits=[],double=[])
        best={}
        for lab in ('dual','matched'):
            G=sorted((g for g in H if g['tag']==lab and g['value'] is not None),key=lambda g:g['value'])
            cand=[g['endpoint']for g in G]
            for g in G[:2]:
                r=refine(M,B,g,x,a0,.32);records['refits'].append(dict(arm=lab,entries=r))
                cand.extend(np.asarray(q['rows'],float)for q in r if q['side'] is not None)
            for g in G[:1]:
                r=second(M,g,a0,4);records['double'].append(dict(arm=lab,entries=r))
                cand.extend(np.asarray(q['endpoint']['rows'],float)for q in r if q['endpoint']['side'] is not None)
            for c in cand:
                f=o/'temp.csv'
                x0=serialization(f,c)
                if all(x0.values()) and max(map(float,x0.values()))<best.get(lab,100):
                    best[lab]=max(map(float,x0.values()))
                    (o/f'{tag}_{lab}.csv').write_bytes(f.read_bytes())
        records.update(best=best,target=a0,legal_hinges={k:sum(g['tag']==k for g in H)for k in ('dual','matched')})
        S.append(clean(records))
        print(tag,records['legal_hinges'],best,flush=True)
        (o/'receipt.json').write_text(json.dumps(S,separators=(',',':'))+'\n')
if __name__=='__main__':main()
