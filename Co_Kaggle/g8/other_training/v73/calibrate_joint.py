"""Causal V72 future60 confirmation; no fitted model or simulator."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json
import sys
import argparse
import numpy as np
from causal_profile import v73_profile_mass
from calibrate_fit import sha,load,req,PROTO,PARENT,MODEL,FIT_IDS,THRESHOLDS
HERE=Path(__file__).parent
JOINT='08d07291cd31c61a0436fc5d521244e1e2817db628e7fca884cc98adbeea4986'
V72='0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5'

def record(index,cache,case,repo,notebook):
    req(sha(HERE/'joint_protocol.json')==JOINT and sha(HERE/'protocol.json')==PROTO,'registration differs')
    req(load(HERE/'calibration.json')['selected_threshold'] is None,'prior-only gate already passed')
    req(sha(notebook)==V72,'wrong canonical V72 source')
    rs=load(index)['records'];req(len(rs)==9 and {z['scenario']['id'] for z in rs}==set(FIT_IDS),'not exact known FIT')
    reg=next(x for x in rs if x['scenario']['id']==case);meta=reg['scenario']
    req(meta['split']=='train' and reg['notebook_sha256']==PARENT and meta['steps']==6048,'wrong role/parent')
    sys.path.insert(0,str(repo))
    from Co_Kaggle.g8.rl.common import simulator as sim
    cls=sim.load_controller(72,path=notebook)
    History=cls.get_action.__globals__['V72TrajectoryHistory']
    # Confirm future bank uses original posterior and not correction factors.
    import inspect
    # exec-compiled notebook source may not have inspect.getsource. The
    # exact pinned bytes are independently readable and source anchors fail closed.
    code=''.join(load(notebook)['cells'][1]['source'])
    req(code.count('future,f_reason=self._future_and_advance(p32,H,s)')==1,'future formula/source changed')
    npz=index.parent/reg['relative_npz'];cp=cache/f'{case}.npz';side=load(cache/f'{case}.json')
    req(sha(npz)==reg['data_sha256']==side['data_sha256'] and sha(cp)==side['cache_sha256']
        and side['model_sha256']==MODEL,'source cache changed')
    hist=History();scores=[];fscores=[];labels=[];pred_days=[]
    with np.load(npz,allow_pickle=False) as d,np.load(cp,allow_pickle=False) as c:
        clock=d['decision_time'].astype('datetime64[m]');day=clock.astype('datetime64[D]')
        req(len(clock)==6048 and np.all(np.diff(clock)==np.timedelta64(5,'m')) and np.array_equal(d['decision_time'],c['decision_time'])
             and np.array_equal(d['room_names'],c['room_names']) and str(c['model_sha'])==MODEL,'cache time/room alignment')
        occ=d['count_now'];head=c['head'];p=c['p'];valid=c['supported'].all(axis=1)
        req(np.array_equal(occ.sum(axis=1),head) and np.array_equal(occ[2:],d['count_action'][:-2]),'capture alignment')
        minute=(clock-day.astype('datetime64[m]')).astype(int)
        weekday=(day.astype(int)+3)%7
        key=tuple(str(x) for x in d['room_names'])
        for t in range(len(clock)):
            if not valid[t] or not np.isfinite(head[t]):
                hist.reset();continue
            pp=p[t,:,:int(head[t])+1].copy()
            # Cache posterior float64 normalized by original filter; bank takes
            # original p only for history/future. No future realized total.
            ans=hist.step(pp,None,float(head[t]),float(minute[t])/60.,int(weekday[t]),key)
            if head[t]!=0. or not 1<=minute[t]//5<=274 or t+15>len(clock):continue
            if not ans.get('supported') or not ans.get('current',{}).get('supported') or not ans.get('future_60min',{}).get('supported'):continue
            q=v73_profile_mass(hist._completed[int(weekday[t]>=5)],p.shape[1],int(minute[t]//5))
            if q is None:continue
            future=np.asarray(ans['future_60min']['distribution'],dtype=float)
            req(future.ndim==2 and future.shape[0]==p.shape[1] and np.allclose(future.sum(1),1.,atol=2.e-6,rtol=0.)
                and not ans['future_60min']['conditioned_on_future_total'],'future contract changed')
            scores.extend(q[0].max(axis=0).tolist());fscores.extend((1.-future[:,0]).tolist())
            # Retrospective actual label read only after causal prediction.
            labels.extend(np.any(occ[t+2:t+15]>0.,axis=0).tolist());pred_days.extend([str(day[t])]*p.shape[1])
    sc=np.asarray(scores);fs=np.asarray(fscores);y=np.asarray(labels,bool);dates=np.asarray(pred_days)
    vals={}
    for th in THRESHOLDS:
        sel=(sc>=th)&(fs>=th)
        vals[str(th)]=dict(predicted=int(sel.sum()),true_positive=int((sel&y).sum()),
            predicted_days=int(len(set(dates[sel]))),precision=float(np.mean(y[sel])) if sel.any() else None)
    out=dict(climate=meta['climate_group'],case=case,supported_room_ticks=int(len(y)),actual_future_event=int(y.sum()),thresholds=vals,
        source_pins={'capture_sha256':reg['data_sha256'],'cache_sha256':side['cache_sha256'],'frozen_model_sha256':MODEL})
    (HERE/f'joint-{case}.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(case,vals,flush=True)

def combine():
    cases={c:load(HERE/f'joint-{c}.json') for c in FIT_IDS};pooled={}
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
    result=dict(protocol_sha256=JOINT,parent_protocol_sha256=PROTO,profile_source_sha256=sha(HERE/'causal_profile.py'),
        source_sha256=sha(__file__),canonical_v72_sha256=V72,threshold_cases=cases,threshold_aggregate=pooled,selected_threshold=chosen,
        scope='No fitted model. Known FIT causal V72 trajectory future60 replay from original posterior caches, stricter positive intent confirmation. Descriptive correlated labeled room ticks, no vacancy admission or score. No independent CAL/final data.')
    (HERE/'joint_calibration.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(pooled,indent=2));print('chosen',chosen)
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('mode',choices=('case','combine'));q.add_argument('--index',type=Path);q.add_argument('--cache',type=Path);q.add_argument('--case',choices=FIT_IDS)
    q.add_argument('--repo',type=Path);q.add_argument('--notebook',type=Path)
    a=q.parse_args()
    if a.mode=='case':record(a.index,a.cache,a.case,a.repo,a.notebook)
    else:combine()
