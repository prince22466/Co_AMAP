"""Select positive intent threshold from nine authorized known FIT traces only."""
from pathlib import Path
import json
import hashlib
from collections import Counter
import argparse
import numpy as np
from causal_profile import v73_profile_mass
HERE=Path(__file__).parent
PROTO='e5382204dc64450a56b93bfe015286189b962ba8c11b2a6b62392d8b8c31687b'
PARENT='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
MODEL='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
FIT_IDS=tuple(f'tr-count{i:02}' for i in range(1,10))
THRESHOLDS=(.35,.45,.55,.65,.75,.85)
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main(index,cache):
    req(sha(HERE/'protocol.json')==PROTO,'changed registration')
    rs=load(index)['records'];req(len(rs)==9 and {z['scenario']['id'] for z in rs}==set(FIT_IDS),'not exact known FIT')
    pins={};cases={}
    for reg in sorted(rs,key=lambda z:z['scenario']['id']):
        meta=reg['scenario'];case=meta['id']
        req(meta['split']=='train' and reg['notebook_sha256']==PARENT and meta['steps']==6048,'wrong role/parent')
        npz=index.parent/reg['relative_npz'];cp=cache/f'{case}.npz';side=load(cache/f'{case}.json')
        req(sha(npz)==reg['data_sha256']==side['data_sha256'] and sha(cp)==side['cache_sha256']
            and side['model_sha256']==MODEL,'source cache changed')
        with np.load(npz,allow_pickle=False) as d,np.load(cp,allow_pickle=False) as c:
            clock=d['decision_time'].astype('datetime64[m]');day=clock.astype('datetime64[D]')
            req(len(clock)==6048 and np.all(np.diff(clock)==np.timedelta64(5,'m')) and np.array_equal(d['decision_time'],c['decision_time'])
                 and np.array_equal(d['room_names'],c['room_names']) and str(c['model_sha'])==MODEL,'cache time/room alignment')
            occ=d['count_now'];head=c['head'];p=c['p'];valid=(c['supported']&c['room_supported']).all(axis=1)
            req(np.array_equal(occ.sum(axis=1),head) and np.array_equal(occ[2:],d['count_action'][:-2]),'capture alignment')
            minute=(clock-day.astype('datetime64[m]')).astype(int)
            group=(day.astype(int)+3)%7>=5
            bank=[[],[]];last_day=None;scores=[];labels=[];pred_by_day=[]
            # Runtime commits the previous full observed day's slots at 00:05
            # after that day's final interval ended at midnight.
            for date in np.unique(day):
                ix=np.flatnonzero(day==date)
                # Build current day decisions with only earlier completed days.
                g=int(group[ix[0]])
                if len(bank[g])>=3:
                    for t in ix:
                        slot=int(minute[t]//5)
                        if head[t]!=0. or slot<1 or slot>274 or t+15>len(clock):continue
                        if not valid[t] or not np.isfinite(p[t]).all():continue
                        z=v73_profile_mass(bank[g],p.shape[1],slot)
                        if z is None:continue
                        scores.extend(z[0].max(axis=0).tolist())
                        labels.extend(np.any(occ[t+2:t+15]>0.,axis=0).tolist())
                        pred_by_day.extend([str(date)]*p.shape[1])
                # Commit only a totally observed day, including next midnight
                # posterior (the final slot). Not visible to same-day forecasts.
                if len(ix)==288 and ix[0]+288<len(clock):
                    assert minute[ix[0]]==0 and minute[ix[-1]]==1435
                    ids=ix+1
                    if valid[ids].all():
                        bank[g].append((p[ids].copy(),head[ids].copy(),np.ones(288,bool)))
                        bank[g]=bank[g][-10:]
            sc=np.asarray(scores);y=np.asarray(labels,bool);dates=np.asarray(pred_by_day)
            vals={}
            for th in THRESHOLDS:
                sel=sc>=th
                vals[str(th)]=dict(predicted=int(sel.sum()),true_positive=int((sel&y).sum()),
                    predicted_days=int(len(set(dates[sel]))),precision=float(np.mean(y[sel])) if sel.any() else None)
            cases[case]=dict(climate=meta['climate_group'],supported_room_ticks=int(len(y)),actual_future_event=int(y.sum()),thresholds=vals)
            pins[case]={'capture_sha256':reg['data_sha256'],'cache_sha256':side['cache_sha256'],'frozen_model_sha256':MODEL}
    pooled={}
    for th in THRESHOLDS:
        key=str(th);grouped={}
        for g in ('fairbanks','phoenix','singapore'):
            ss=[x['thresholds'][key] for x in cases.values() if x['climate']==g]
            n=sum(x['predicted'] for x in ss);pos=sum(x['true_positive'] for x in ss)
            grouped[g]=dict(predicted=n,true_positive=pos,buildings=sum(x['predicted']>0 for x in ss),precision=pos/n if n else None)
        n=sum(x['predicted'] for x in grouped.values());tp=sum(x['true_positive'] for x in grouped.values())
        pr=tp/n if n else None
        gate=(pr is not None and pr>=.75 and all(x['predicted']>=25 and x['buildings']>=2 and x['precision']>=.55 for x in grouped.values()))
        pooled[key]=dict(predicted=n,true_positive=tp,precision=pr,climates=grouped,gate_pass=gate)
    chosen=next((x for x in THRESHOLDS if pooled[str(x)]['gate_pass']),None)
    result=dict(protocol_sha256=PROTO,profile_source_sha256=sha(HERE/'causal_profile.py'),calibration_source_sha256=sha(__file__),
        source_pins=pins,threshold_cases=cases,threshold_aggregate=pooled,selected_threshold=chosen,
        scope='Known FIT descriptive calibration of completed-day prior-only positive future room occupancy evidence at public aggregate zero; correlated rows, not unseen precision, no vacancy admission or score. Runtime late +60 confirmation is additional conservative restriction not used in threshold selection.')
    (HERE/'calibration.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in pooled.items()},indent=2));print('chosen',chosen)
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('index',type=Path);q.add_argument('cache',type=Path);a=q.parse_args();main(a.index,a.cache)
