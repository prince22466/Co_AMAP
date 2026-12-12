"""Verify inclusions, independence and saved-byte counts without fitting."""
import json
from itertools import chain
from pathlib import Path
import numpy as np
from .certificate import ROOT,verify,system,instance
from .physical import SCOPE,sha,save,verify_saved,t,AX,G,TOP,BOT,CEN,TRIPS

def run():
    D=ROOT/'cuts';T=ROOT/'trial'
    proofs=json.loads((D/'summary.json').read_text())
    dependencies={}
    for m in proofs:
        q=json.loads((D/(m['name']+'.json')).read_text())
        I=instance(m['ids'],m['update'])
        assert q['instance']==I
        cert=verify(I,q['tree'])
        assert all(m[k]==v for k,v in cert.items())
        A,F,C=system(I)
        active=set(F)|set(chain.from_iterable(C))
        used={x for k in active for x in A[k][2][:2]}
        dependencies[m['name']]=sorted(used)
    for k in ['bottom_reconnect','bottom_control']:
        assert set(dependencies['top_reconnect']).isdisjoint(dependencies[k])
    assert len(proofs)==17
    r=json.loads((T/'receipt.json').read_text())
    audit=json.loads((T/'four_route_audit.json').read_text())
    assert audit['receipt_sha256']==sha(T/'receipt.json')
    assert len(audit['csv'])==8
    Y=[]
    for arm,case in enumerate(r['records']):
        theta=t.copy()
        changed=[v for j,tr in enumerate(TRIPS) if arm&(1<<j) for v in tr]
        assert set(case['changed_labels'])==set(changed)
        theta[changed]=np.deg2rad(38.5)
        for stage in ['wing','center_reconnected']:
            w=case[stage]; labels=w['labels'];f=T/w['exact']['csv']
            raw=audit['csv'][f.name]
            assert raw['sha256']==sha(f)==w['exact']['sha256']
            assert len(raw['verdict'])==4 and all(z['reason']=='ok'for z in raw['verdict'].values())
            target=max(float(z['side'])for z in raw['verdict'].values())
            assert target<=SCOPE['width_gate'] and target==w['exact']['side']
            assert set(labels)==set(np.r_[AX,TOP,BOT] if stage=='wing' else np.r_[AX,G])-set(w['removed'])
            assert raw['n']==len(labels)==w['remaining']
            if stage=='center_reconnected':assert set(CEN)<=set(labels)
            g=verify_saved(f,target,labels,theta)
            assert g['all_pairs']==len(labels)*(len(labels)-1)//2
            Y.append(dict(arm=case['name'],stage=stage,n=len(labels),width=target,checks=g))
    summary=dict(physical=Y,integer_leaves=sum(p['leaves']for p in proofs),
                 dependencies={m:v for m,v in dependencies.items() if not m.startswith('minimal')},
                 minimum_credits=2,cap=144,critical_arms_closed=True)
    save(ROOT/'audit.json',summary)
    print(summary['dependencies'],summary['integer_leaves'],[y['n']for y in Y])
if __name__=='__main__':run()

