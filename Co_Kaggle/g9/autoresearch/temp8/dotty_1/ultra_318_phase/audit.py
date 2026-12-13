"""Recheck archived phase partitions, chosen cores, and physical lower CSVs."""
import argparse,io,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from ..ultra_318.strike import E,fold,verts,flow,intra,hv
from ..ultra_318.audit_bank import chord_vertex
from .phase import DUAL,TRIPLE,interval,make,clip_domain,chord_low,solve_lp
from .cohere import phase_subproblem

def independent_guard(P,G,L,B,cuts):
    Q,K,lo,hi,ids=clip_domain(P,G,L,B)
    seed=int(L*1e7)+len(Q)
    rng=np.random.default_rng(seed)
    err=0.
    checked=0
    for idx in rng.choice(len(Q),min(16,len(Q)),replace=False):
        for axis in (0,1):
            X=np.asarray(cuts[(idx+axis)%len(cuts)]['X' if axis==0 else 'Y'])
            a=fold(Q[idx,2]);s=np.sin(a);c=np.cos(a)
            outa=(c+s)*.5;ina=(c-s)*.5
            z=(X[:,None]-Q[idx,axis]+np.array([outa,-outa,ina,-ina])[None,:]).ravel()
            samples=np.unique(np.r_[lo[idx,axis],hi[idx,axis],np.clip(z,lo[idx,axis],hi[idx,axis])])
            Z=np.repeat(Q[idx:idx+1],len(samples),axis=0);Z[:,axis]+=samples
            m=float(np.min(chord_vertex(verts(Z),X,axis).sum(axis=0)))
            o=float(chord_low(Q[idx:idx+1],X,lo[idx:idx+1],hi[idx:idx+1],axis)[0])
            err=max(err,abs(m-o));checked+=1
    assert err<1e-8
    return dict(checked=checked,max_error=err)

def cover(t):
    closed=[np.asarray(z['phase']) for z in t['nodes'] if z['closed']]
    open_=[np.asarray(q['phase']) for q in t['frontier']]
    leaves=[*closed,*open_];B=np.asarray(t['root'])
    for i,b in enumerate(leaves):
        assert np.all(b[:,:,0]>=B[:,:,0]-1e-12) and np.all(b[:,:,1]<=B[:,:,1]+1e-12)
        for a in leaves[:i]:
            ol=np.minimum(b[:,:,1],a[:,:,1])-np.maximum(b[:,:,0],a[:,:,0])
            assert min(ol.ravel())<=2e-15
    volume=lambda a:float(np.prod(a[:,:,1]-a[:,:,0]))
    ratio=sum(map(volume,leaves))/volume(B)
    assert abs(ratio-1.)<2e-12
    return dict(closed_volume_ratio=sum(map(volume,closed))/volume(B),leaf_count=len(leaves),
                covering_volume_ratio=ratio)

def witness(path,L):
    [(n,d)]=list(groups(path));m={'decimal':d,'python':[[repr(float(x)) for x in r] for r in d]}
    for label,mode in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        t=pd.read_csv(path,float_precision=mode).to_csv(index=False);D=pd.read_csv(io.StringIO(t),dtype=str)
        m[label]=list(map(tuple,D[['x','y','angle']].to_numpy()))
    rr={}
    for k,raw in m.items():
        P=np.asarray(raw,float);v=verts(P).reshape(-1,2);r=verify((n,raw))
        assert np.min(v)>=-1e-10 and np.max(v)<=L+1e-10 and intra(P)>=2e-8 and r[2] is not None
        rr[k]=float(r[2])
    return rr

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('bank',type=Path);a.add_argument('directory',type=Path)
    a.add_argument('coherent',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    base=json.loads(args.bank.read_text())
    phase=json.loads((args.directory/'report.json').read_text())
    shared=json.loads((args.coherent/'report.json').read_text())
    records=[]
    for r in phase:
        L=r['L'];n=r['model']
        b=next(x for x in base if x['L']==L and x['mode']=='dual_45_m29')
        cuts=b['cut_log'][:b['records'][-1]['cuts']]
        specs=DUAL if n=='dual' else TRIPLE
        P,G=make(L,specs);p=r['partition']
        rr=dict(L=L,model=n,coverage=cover(p),closed_records=[],geometric_guard=independent_guard(P,G,L,np.asarray(p['root']),cuts),concrete=[])
        for B,lim,label in [(interval(v['radius'],len(specs)),v['bound'],f"radius {v['radius']}") for v in r['radials'] if v['closed']]+[(np.asarray(v['phase']),v['bound'],v['id']) for v in p['nodes'] if v['closed']]:
            z=solve_lp(P,G,L,B,cuts)
            assert z['closed'] and abs(z['bound']-lim)<2e-6
            rr['closed_records'].append(dict(label=label,cap=z['bound']))
        for q in r['concrete']:
            s=np.asarray(q['shift'])
            for h in q['history']:
                if not h.get('physical_core'):continue
                ids=h['used_master_ids'];U=P[ids].copy();U[:,:2]+=s[G[ids]]
                assert intra(U)>=2e-8
                assert np.min(np.minimum(U[:,:2],L-U[:,:2])-hv(U)[:,None])>=2e-8
                Z=flow(U,*map(np.asarray,h['network']['strikes']),L)
                assert Z['bound']+len(U)==h['conditioned_cap']
                rr['concrete'].append(dict(tilted=len(U),arbitrary_axis_placement_cap=h['conditioned_cap'],min_gap=intra(U)))
        if r['lower'] is not None:
            rr['four_route_lower']=witness(args.directory/r['lower']['path'],L)
        if n=='bridge':
            record=next(v for v in shared if v['L']==L)
            rr['compatible_search_conflicts']=[]
            for h in record['hist']:
                if not h.get('phase',{}).get('conflict'):continue
                ids=h['master_ids'];y=phase_subproblem(P[ids],G[ids],L,np.asarray(record['phase_box']))
                assert y['conflict'] and y['status']==h['phase']['status']
                rr['compatible_search_conflicts'].append(y)
        print(L,n,rr['coverage'],len(rr['closed_records']),[x['arbitrary_axis_placement_cap'] for x in rr['concrete']],flush=True)
        records.append(rr)
    args.out.write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
