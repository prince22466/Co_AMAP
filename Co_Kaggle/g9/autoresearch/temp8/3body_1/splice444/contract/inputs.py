import hashlib
from pathlib import Path
import json
import numpy as np
from closure import Pair, members
from material import source, parents, ensure

REGISTRATION='979a0cbb08246094e533e40a5e3ac72e59a04a6d'
CONTROL=Path(__file__).resolve().parent.parent/'sealed'
HASH='7bad8665565696ba8e67d71cc49aa0588fbfb5f994f64551f7cede7c39845e50'
TARGET=21.56450
S13=21.56469316774955


def decimal(z):
    return [[format(x,'.17g') for x in row] for row in z]


def inputs(s13):
    raw=(CONTROL/'receipt.json').read_bytes()
    ensure(hashlib.sha256(raw).hexdigest()==HASH,'stage one manifest')
    log=json.loads(raw)
    saved=next(r for r in log['records'] if r['pair']==[2,12])
    a,core,end,info=source(s13)
    ensure(log['source']==info,'source record')
    bank={k:q for k,q in enumerate(parents(a)) if k in [2,12]}
    p=Pair(bank[2],bank[12],core,end)
    ans={}
    for arm in ('crossed','straight'):
        U=int(saved[arm]['A'],16)
        z=p.choose(U)
        data='square_id,x,y,angle\n'+''.join(
            f'{i},{x},{y},{t}\n' for i,(x,y,t) in enumerate(decimal(z)))
        sha=hashlib.sha256(data.encode()).hexdigest()
        ensure(sha==log['first'][arm]['replay']['sha'],'saved initial pose digest')
        keep=np.zeros(444,bool)
        keep[list(members(U))]=True
        # Both selectors are expressed in the common matched A labels.
        q=np.where(keep[:,None],p.a,p.b[p.m])
        ans[arm]=(q,keep,sha)
    return ans
