"""Audit every full-count node, its parent transition and the two-arm comparison."""
import gzip, json, sys, hashlib
from pathlib import Path
from decimal import Decimal as D
import numpy as np
from walk import parse_nodes,edge,verify,group

def independent_gaps(p):
    # Directly project all four actual vertices; do not reuse the refit
    # separator selection or its support-function implementation.
    a=p[:,2];c=np.cos(a);s=np.sin(a);ux=np.c_[c,s];uy=np.c_[-s,c]
    vertex=np.stack([x*ux+y*uy for x,y in [(-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)]],axis=1)+p[:,None,:2]
    i,j=np.triu_indices(len(p),1)
    u=np.stack([ux[i],uy[i],ux[j],uy[j]],axis=1)
    a=np.einsum('nvd,nud->nvu',vertex[i],u); b=np.einsum('nvd,nud->nvu',vertex[j],u)
    return np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
def run(src,out):
    summary=json.loads((out/'summary.json').read_text());archive=json.loads(gzip.decompress((out/'nodes.json.gz').read_bytes()))
    assert hashlib.sha256(src.read_bytes()).hexdigest()==summary['baseline_sha256']
    tapes=(out/'tapes.json').read_bytes();assert hashlib.sha256(tapes).hexdigest()==summary['tape_sha256']
    tapes=json.loads(tapes);source=group(src,132);basev=verify(source,132)
    assert basev==summary['source']
    baseline=max(D(x['side']) for x in basev.values())
    def vals(bb):
        p=parse_nodes(bb);g=independent_gaps(p);graph= edge(p)
        assert np.max(abs(g-graph[0]))<1e-12
        return g,graph[1]
    store={};old0,fp0=vals(source);err=0
    for sha,blob in archive.items():
        b=blob.encode();assert hashlib.sha256(b).hexdigest()==sha
        qq=verify(b,132);assert all(t['reason']=='ok' for t in qq.values())
        store[sha]=(*vals(b),max(D(t['side']) for t in qq.values()),qq)
    records=json.loads((out/'walks.json').read_text());rebound={}
    for run in records:
        up=run['arm']=='diverse';g=old0;L=baseline;seen={fp0};accepted=[];path=[]
        assert [x['proposal'] for x in run['trace']]==tapes[run['tape']]['tape']
        for k,r in enumerate(run['trace']):
            assert float(L)==r['prior']
            if r['status']!='legal':continue
            d,f,v,qq=store[r['sha256']]
            assert {k:x['side'] for k,x in qq.items()}==r['three_route_sides'] and r['side']==str(v)
            lost=int(np.sum((g<1e-5)&(d>.025)));new=int(np.sum((d<1e-5)&(g>.025)))
            assert f==r['fp'] and lost==r['lost'] and new==r['new']
            novel=f not in seen and min(lost,new)>0
            ok=v<L-D('.000001') or (abs(v-L)<=D('.000001') and novel) or (up and novel and v<=baseline+D('1.25'))
            assert ok==r['accepted']
            if ok:
                accepted.append(k);seen.add(f);g,L=d,v;path.append(v)
        assert accepted==run['accepted'] and L==D(run['end'])
        drop=max((a-b for i,a in enumerate(path) for b in path[i+1:]),default=D(0))
        rebound[f'{run["tape"]}_{run["arm"]}']=str(drop)
    c=json.loads((out/'control.json').read_text())
    for arm in ['monotone','diverse']:
        z=verify((out/f'control_{arm}.csv').read_bytes(),5);assert max(D(t['side']) for t in z.values())==D(c[arm]['best'])
    assert c['monotone']['accepted']==[] and c['diverse']['accepted']==[0,1]
    result=dict(unique_real_nodes_three_route_replayed=len(store),real_legal_visits=sum(r['status']=='legal' for s in records for r in s['trace']),
                independently_checked_contact_transition_count=sum(len(r['trace']) for r in records),
                largest_drop_after_accepted_uphill=max(rebound.values(),key=D),per_tape_downhill_from_prior_peak=rebound)
    (out/'checks.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
