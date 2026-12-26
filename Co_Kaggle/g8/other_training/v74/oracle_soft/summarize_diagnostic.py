"""Aggregate private known-FIT oracle ablation receipts; no raw output."""
from pathlib import Path
import argparse,hashlib,json,numpy as np
from tail_detail import detail
import v73_metrics as M
CASES=('tr-count01','tr-count04','tr-count05','tr-count07'); TERMS=('loss','energy','carbon','comfort')
def read(p):return json.loads(Path(p).read_text())
def pair(c,baseline,arm):
    p=Path(c+'-oracle_soft.json');q=Path(baseline)/(c+'.json' if arm=='v73' else 'result-'+c+'-v72.json')
    a,b=read(q),read(p)
    assert a['metrics']['occupancy_and_time_sha256']==b['metrics']['occupancy_and_time_sha256']
    assert a['source_pins']==b['source_pins'] and a['steps']==b['steps']==2592
    with np.load(q.with_suffix('.private-npz.npz'),allow_pickle=False) as za,np.load(p.with_suffix('.private-npz.npz'),allow_pickle=False) as zb:
        x,y=za['rooms'],zb['rooms'];assert np.array_equal(za['room_names'],zb['room_names']);assert np.array_equal(x[:,:,[0,2,3]],y[:,:,[0,2,3]])
        tails={k:detail(x,y,slice(None),k) for k in ('absolute','hot','cold')}
    at,bt=({k:d['metrics'][k] for k in TERMS} for d in (a,b));changed=sum(x['action']!=y['action'] for x,y in zip(a['local_step_receipts'],b['local_step_receipts']));assert b['oracle_substitutions']>0
    return dict(case=c,baseline_arm=arm,baseline=at,oracle_soft=bt,relative_change_pct={k:100*(bt[k]/at[k]-1) if at[k]!=0 else None for k in TERMS},baseline_raw_kwh=a['meters'],oracle_raw_kwh=b['meters'],changed_actions=changed,actual_occupancy_verified=True,target_steps=b['active_target_steps'],supported_steps=b['intent_supported_steps'],oracle_substitutions=b['oracle_substitutions'],oracle_skipped=b['oracle_skipped'],material_tail=tails,both_no_added_storage_faults=b['steps_with_storage_fault']<=a['steps_with_storage_fault'] and b['steps_with_outstanding']<=a['steps_with_outstanding'])
def main(prior,older):
    a=read('tr-count01-v73.json');b=read(prior/'tr-count01.json');k=(set(a)|set(b))-{'elapsed_s','scope','oracle_substitutions','oracle_skipped'};assert all(a[x]==b[x] for x in k);assert a['oracle_substitutions']==0
    with np.load('tr-count01-v73.private-npz.npz',allow_pickle=False) as x,np.load(prior/'tr-count01.private-npz.npz',allow_pickle=False) as y:assert set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x.files)
    p=[pair(c,base,arm) for arm,base in [('v73',prior),('v72',older)] for c in CASES];summary={}
    for arm in ('v73','v72'):
        x=[r for r in p if r['baseline_arm']==arm];a={k:float(np.mean([r['baseline'][k] for r in x])) for k in TERMS};b={k:float(np.mean([r['oracle_soft'][k] for r in x])) for k in TERMS};summary[arm]=dict(baseline=a,oracle_soft=b,relative_change_pct={k:100*(b[k]/a[k]-1) for k in TERMS},changed_actions=sum(r['changed_actions'] for r in x),target_steps=sum(r['target_steps'] for r in x),new_gt2=sum(r['material_tail']['absolute']['new_crossing_gt_2_K'] for r in x),max_pair_increase_K=max(r['material_tail']['absolute']['maximum_increase_K'] for r in x))
    result=dict(scope='Known-FIT oracle urgency substitution under same causal V73 readiness support and behavior; diagnostic only, not a deployable controller. Prior labels not exported. Full 9-day actual simulator score, no retune.',protocol_sha256=hashlib.sha256(Path('protocol_v74.json').read_bytes()).hexdigest(),parity2_592_steps=True,actual_oracle_scored_steps=4*2592,summary=summary,pairs=p)
    Path('aggregate.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2));
    for r in p:print(r['case'],r['baseline_arm'],r['relative_change_pct'],r['material_tail']['absolute']['maximum_increase_K'],r['material_tail']['absolute']['new_crossing_gt_2_K'],r['material_tail']['absolute']['worst_candidate_deviation_K'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reviewed-v73',type=Path,required=True);p.add_argument('--v72-archive',type=Path,required=True);a=p.parse_args();main(a.reviewed_v73,a.v72_archive)
