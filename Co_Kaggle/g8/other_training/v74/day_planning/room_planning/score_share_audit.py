"""First-room priority audit of existing V72 original posterior history.
Forecast at day start from earlier completed day posteriors only. Retrospective
actual room count used exclusively after forecast as evaluator. Not controller.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
MODEL='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compare(score,truth,k):
 # Ties are evaluated without arbitrary room ordering. Exact probabilities
 # under uniform random tie resolution (one score vector per room).
 s=np.asarray(score,float);n=len(s);assert n>=k
 cutoff=np.sort(s)[-k];above=s>cutoff;tie=s==cutoff;remaining=k-int(above.sum())
 actual=truth>0
 weights=above.astype(float)+tie.astype(float)*remaining/int(tie.sum())
 # fraction of occupants covered by selected rooms, plus singleton/multi hit.
 covered=float(np.dot(weights,truth)/truth.sum())
 # P(at least one occupied room included): hypergeometric probability
 # among tied rooms, conditional on none selected above.
 if np.any(above&actual):hit=1.
 else:
    import math
    n_t=int(tie.sum());n_bad=int(np.sum(tie&~actual))
    miss=math.comb(n_bad,remaining)/math.comb(n_t,remaining) if n_bad>=remaining else 0.
    hit=1.-miss
 return hit,covered

def main(index,cache,out):
 rs=json.loads(index.read_text())['records'];events=[];pins={}
 for r in sorted(rs,key=lambda z:z['scenario']['id']):
    m=r['scenario'];case=m['id'];assert m['split']=='train'
    p=index.parent/r['relative_npz'];cp=cache/f'{case}.npz';side=json.loads(cp.with_suffix('.json').read_text())
    assert sha(p)==r['data_sha256']==side['data_sha256'] and sha(cp)==side['cache_sha256'] and side['model_sha256']==MODEL
    pins[case]=dict(capture_sha256=sha(p),cache_sha256=sha(cp))
    with np.load(p,allow_pickle=False) as d,np.load(cp,allow_pickle=False) as c:
      t=d['decision_time'].astype('datetime64[m]');day=t.astype('datetime64[D]');slot=((t-day)/np.timedelta64(1,'m')).astype(int)
      assert np.array_equal(d['decision_time'],c['decision_time']) and np.array_equal(d['room_names'],c['room_names'])
      assert np.array_equal(d['count_now'].sum(axis=1),c['head']) and np.array_equal(d['count_now'][2:],d['count_action'][:-2])
      pp=c['p'];head=c['head'];true=d['count_now'];n=true.shape[1]
      valid=(c['supported']&c['room_supported']).all(axis=1)
      area=d['X'][0,:,d['feature_names'].tolist().index('area_cells')].astype(float)
      assert np.isfinite(area).all()
      bank={0:[],1:[]}
      for date in np.unique(day):
        ix=np.flatnonzero(day==date)
        if len(ix)!=288:continue
        group=int((date.astype(int)+3)%7>=5)
        first=ix[head[ix]>0]
        if len(first)==0:continue
        t0=int(first[0]);y=true[t0].copy() # evaluator, aligned action at t0-2
        if len(bank[group])>=2:
            data=bank[group][-10:]
            weights={
             'posterior_first_slot':np.mean([z[0] for z in data],axis=0),
             'posterior_first15min':np.mean([z[1] for z in data],axis=0),
             'posterior_expected_count_first15min':np.mean([z[2] for z in data],axis=0),
             'donor_mean_share':np.mean([z[3] for z in data],axis=0),
             'latest_first15min':data[-1][1],
             'area_only':area,
             'uniform':np.ones(n)}
            rr=dict(case=case,climate=m['climate_group'],singleton=int((y>0).sum())==1,histories=len(data),rooms=n,result={})
            for name,w in weights.items():
                rr['result'][name]={f'top{k}':compare(w,y,k) for k in (1,2)}
            events.append(rr)
        # Bank is updated after full day. No true labels used in its contents.
        if t0+2<=ix[-1] and np.all(valid[t0:t0+3]) and np.isfinite(pp[t0:t0+3]).all():
            z=pp[t0:t0+3];assert np.allclose(z.sum(axis=2),1.,atol=2e-6) and np.all(z>=0)
            # Original posterior, not fitted count truth. First three observed
            # positive-reading intervals define morning room-priority feature.
            bank[group].append((1.-z[0,:,0],np.max(1.-z[:,:,0],axis=0),np.mean(z@np.arange(z.shape[2]),axis=0),
                        np.mean((z@np.arange(z.shape[2]))/np.maximum(head[t0:t0+3,None],1.),axis=0)))
            bank[group]=bank[group][-10:]
 def summarize(ev):
    if not ev:return {}
    return {name:{k:dict(hit_rate=float(np.mean([r['result'][name][k][0] for r in ev])),occupant_weighted_coverage=float(np.mean([r['result'][name][k][1] for r in ev]))) for k in ('top1','top2')} for name in ev[0]['result']}
 singleton=[r for r in events if r['singleton']]
 result=dict(scope="Known FIT V72 original posterior, prior complete days only. Opening priority diagnostic, not independently validated controller forecast.",model_sha256=MODEL,source_pins=pins,n_events=len(events),n_singletons=len(singleton),all_events=summarize(events),singleton_events=summarize(singleton),climates={cl:dict(n=sum(r['climate']==cl for r in events),metrics=summarize([r for r in events if r['climate']==cl])) for cl in sorted(set(r['climate'] for r in events))})
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print({k:v for k,v in result.items() if k not in ('source_pins','climates')})
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.index,a.cache,a.out)
