"""Aggregate actual known-FIT replay receipts and matched-state probe; no raw output."""
from pathlib import Path
import argparse,json,hashlib,numpy as np
from tail_detail import detail
import v73_metrics as M
HERE=Path(__file__).resolve().parent
CASES=('tr-count01','tr-count04','tr-count05','tr-count07')
TERMS=('loss','energy','carbon','comfort')
V73=Path('/tmp/v73-review70-jDwP/actual_final')
V72=Path('/tmp/v73-causal-planner')
def read(p):return json.loads(Path(p).read_text())
def cmp0(case):
    actual=read(HERE/f'result-{case}-v73.json')
    old=read(V73/f'{case}.json')
    for k in ('notebook_sha256','source_pins','steps','observation_sha256','metrics','meters','local_step_receipts'):
        assert actual[k]==old[k],(case,k)
    return True
def risk(p):
    with np.load(Path(p).with_suffix('.private-risk.npz'),allow_pickle=False) as f:x=f['rows']
    assert x.ndim==3 and x.shape[-1]==13
    prop=x[:,:,1]>0;adm=x[:,:,2]>0
    true=(x[:,:,5]==0)&(x[:,:,6]==0)
    assert not np.any(adm&~prop)
    den=int(prop.sum())
    return dict(raw_proposals=den,raw_true=int((prop&true).sum()),raw_false_joint=int((prop&~true).sum()),
        accepted=int(adm.sum()),accepted_true=int((adm&true).sum()),accepted_false_joint=int((adm&~true).sum()),
        accepted_false_action=int((adm&(x[:,:,6]>0)).sum()),
        rejected=int((prop&~adm).sum()),retained_rate=float(adm.sum()/den) if den else None,
        joint_vacancy_precision=float((adm&true).sum()/adm.sum()) if adm.any() else None)
def pair(case,arm,basearm):
    c=HERE/f'result-{case}-{arm}.json'
    b=V73/f'{case}.json' if basearm=='v73' else V72/f'result-{case}-v72.json'
    a,d=read(b),read(c)
    assert d['actual_label_timeline_verified'] and a['source_pins']==d['source_pins'] and a['steps']==d['steps']==2592
    assert a['metrics']['occupancy_and_time_sha256']==d['metrics']['occupancy_and_time_sha256']
    with np.load(b.with_suffix('.private-npz.npz'),allow_pickle=False) as na,np.load(c.with_suffix('.private-npz.npz'),allow_pickle=False) as nd:
        x,y=na['rooms'],nd['rooms'];assert np.array_equal(na['room_names'],nd['room_names']) and np.array_equal(x[:,:,[0,2,3]],y[:,:,[0,2,3]])
        tails={k:detail(x,y,slice(None),k) for k in ('absolute','hot','cold')}
        # Room-level first/reopening after >=60 minutes factual vacancy, compare
        # first occupied hour. Each room-tick included once across overlapping windows.
        m=np.zeros(x.shape[:2],dtype=bool)
        for j in range(x.shape[1]):
            streak=0
            for t,occ in enumerate(x[:,j,0]>0):
                if not occ:streak+=1
                else:
                    if streak>=12:m[t:min(t+12,len(x)),j]=True
                    streak=0
        # Use mask via occupancy only in evaluator.
        xx=x.copy();yy=y.copy()
        xx[:,:,0]=np.where(m,xx[:,:,0],0.);yy[:,:,0]=np.where(m,yy[:,:,0],0.)
        arrivals={k:detail(xx,yy,slice(None),k) for k in ('absolute','cold','hot')}
    at,bt=({k:i['metrics'][k] for k in TERMS} for i in (a,d))
    tail_fail=M.tails_no_worse(d['metrics'],a['metrics'])
    s=dict(case=case,arm=arm,baseline=basearm,baseline_scores=at,candidate_scores=bt,
       relative_change_pct={k:100*(bt[k]/at[k]-1) if at[k]!=0 else None for k in TERMS},
       baseline_kwh=a['meters'],candidate_kwh=d['meters'],changed_actions=sum(x['action']!=y['action'] for x,y in zip(a['local_step_receipts'],d['local_step_receipts'])),
       material_tails=tails,arrival_tails=arrivals,tail_metric_failures=len(tail_fail),
       no_added_storage_faults=d['steps_with_storage_fault']<=a['steps_with_storage_fault'] and d['steps_with_outstanding']<=a['steps_with_outstanding'],
       candidate_admission=risk(c),baseline_admission=risk(HERE/f'result-{case}-v73.json') if basearm=='v73' else None,
       qualification=all(bt[k]<=at[k] for k in TERMS) and not tail_fail)
    return s
def matched():
    b=V73/'tr-count04.json';c=HERE/'result-tr-count04-matched.json'
    a,d=read(b),read(c)
    assert d['matched_from']==2328 and d['native_archive_action_checks']==2328
    assert a['metrics']['occupancy_and_time_sha256']==d['metrics']['occupancy_and_time_sha256']
    with np.load(b.with_suffix('.private-npz.npz'),allow_pickle=False) as na,np.load(c.with_suffix('.private-npz.npz'),allow_pickle=False) as nd,np.load(c.with_suffix('.private-risk.npz'),allow_pickle=False) as r:
        x,y=na['rooms'],nd['rooms'];assert np.array_equal(x[:2328],y[:2328]);p=r['rows']
        name=str(na['room_names'][6])
        checkpoints=[]
        for t in (2328,2329):
            v=p[p[:,0,0]==t][0,6]
            checkpoints.append(dict(t=t,room=name,actual_occupancy=float(y[t,6,0]),baseline_temperature_K=float(x[t,6,1]),candidate_temperature_K=float(y[t,6,1]),proposal=bool(v[1]),actual_admission=bool(v[2]),modeled_cold_margin_K=float(v[7]),modeled_hot_margin_K=float(v[8])))
        q=detail(x,y,slice(None),'absolute')
    return dict(scope='Diagnostic predeclared matched-state intervention after exact V73 prefix; not deployed logic.',matched_actions_and_observations=2328,
        checkpoints=checkpoints,baseline_scores={k:a['metrics'][k] for k in TERMS},candidate_scores={k:d['metrics'][k] for k in TERMS},tails=q)
def main():
    parity={c:cmp0(c) for c in CASES};pairs=[pair(c,arm,b) for arm in ('physical','vacancy') for b in ('v73','v72') for c in CASES]
    out={}
    for arm in ('physical','vacancy'):
        for base in ('v73','v72'):
            p=[r for r in pairs if r['arm']==arm and r['baseline']==base]
            a,b=({k:float(np.mean([r[q][k] for r in p])) for k in TERMS} for q in ('baseline_scores','candidate_scores'))
            out[arm+'_'+base]=dict(baseline=a,candidate=b,relative_change_pct={k:100*(b[k]/a[k]-1) for k in TERMS},changed_actions=sum(r['changed_actions'] for r in p),
                new_gt2=sum(r['material_tails']['absolute']['new_crossing_gt_2_K'] for r in p),max_pair_increase_K=max(r['material_tails']['absolute']['maximum_increase_K'] for r in p),qualified_cases=sum(r['qualification'] for r in p),
                candidate_admission={k:sum(r['candidate_admission'][k] for r in p) for k in ('raw_proposals','raw_true','raw_false_joint','accepted','accepted_true','accepted_false_joint','accepted_false_action','rejected')})
            if base=='v73':out[arm+'_'+base]['baseline_admission']={k:sum(r['baseline_admission'][k] for r in p) for k in ('raw_proposals','raw_true','raw_false_joint','accepted','accepted_true','accepted_false_joint','accepted_false_action','rejected')}
    result=dict(scope='Known-FIT only; occupancy guard not certified, no hidden/final test. Physical-only ablation and FIT threshold candidate.',
        protocol_sha256=M.sha(HERE/'protocol_vacancy.json'),parent_sha256='fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2',baseline_replays_exact=parity,summary=out,matched=matched(),pairs=pairs)
    M.write(HERE/'aggregate.json',result)
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v73-archive',type=Path,required=True);p.add_argument('--v72-archive',type=Path,required=True);a=p.parse_args();V73=a.v73_archive;V72=a.v72_archive;main()
