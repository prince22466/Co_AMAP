"""Pair source-pinned outcomes at release vs day-ahead, next opening, and 9d."""
from pathlib import Path
import json,numpy as np
from compare import pair
def read(p):return json.loads(Path(p).read_text())
def pinsig(j):return [j['observation_sha256'],j['metrics']['reward_sha256'],j['metrics']['action_sha256'],j['metrics']['occupancy_and_time_sha256']]
def r3path(c):
 a=Path('r3')/(c+'.json')
 return a if a.exists() else None
def terms(v):
 r=np.array([[float(s['terms'][k]) for k in ('energy','carbon','comfort')] for s in v]);return np.column_stack((r,r.sum(1)))
def get(cand,base):
 a,b=read(base),read(cand);bb=pair(base,cand);X=terms(a['local_step_receipts']);Y=terms(b['local_step_receipts'])
 diff=np.array([i['action']!=j['action'] for i,j in zip(a['local_step_receipts'],b['local_step_receipts'])])
 w=np.flatnonzero([i['active_value'] for i in b['local_step_receipts']])
 with np.load(Path(cand).with_suffix('.private-npz.npz'),allow_pickle=False) as g: z=g['rooms']
 act=z[:,:,0].sum(1)>0; start=np.flatnonzero(act&~np.r_[False,act[:-1]])
 if w.size:
    l,r=w[0],w[-1]+1;assert not diff[:l].any()
    # Ignore left-censored episode start as an opening.
    op=start[(start>=l)&(start<r)]
    n=start[start>=r]
    windows={'before':(0,l),'intervention_until_midnight':(l,r),'next24':(r,min(len(X),r+288)),'next48':(r,min(len(X),r+576))}
    if len(op):windows.update(to_first15=(l,min(len(X),op[0]+3)),to_first60=(l,min(len(X),op[0]+12)))
    if len(n):windows.update(to_next_opening60=(l,min(len(X),n[0]+12)))
    k=np.flatnonzero(diff);lead=(float(op[0]-k[0])*5.) if len(op) and len(k) else None
 else:windows={};l=r=None;lead=None
 windows['full']=(0,len(X))
 def seg(ab):
    i,j=ab
    return {'steps':int(j-i),'changed':int(diff[i:j].sum()),'base':X[i:j].sum(0).tolist(),'delta':(Y[i:j]-X[i:j]).sum(0).tolist()}
 return {'case':a['case'],'first_action_lead_vs_first_opening_min':lead,'term_order':['energy','carbon','comfort','loss'],'segments':{k:seg(v) for k,v in windows.items()},'strict':bb['passes_joint'],'tail_failures':bb['tail_failures'],'worst_increase_K':bb['material_tails']['absolute']['maximum_increase_K'],'new_gt2K':bb['material_tails']['absolute']['new_crossing_gt_2_K'],'metrics_base':a['metrics']['loss'],'metrics_candidate':b['metrics']['loss'],'opening_support_steps':len(w),'value_diagnostics':{k:v for k,v in b['planner_diagnostics'].items() if k.startswith(('day_value','dose_','matched_opening_value'))}}
def main(arm):
 cases=[]
 for p in sorted(Path(arm).glob('tr-count*.json')):
    b=r3path(p.stem) if arm=='dose' else (Path('dose')/p.name if arm=='integrated' else Path('parent')/p.name)
    if b and b.exists():cases.append(get(p,b))
 if not cases:return
 K=('energy','carbon','comfort','loss')
 base=np.array([c['segments']['full']['base'] for c in cases]);d=np.array([c['segments']['full']['delta'] for c in cases]); pct=(100*d.sum(0)/base.sum(0)).tolist()
 best=[min(v,0.) for v in d[:,-1]]
 bestsafe=[min(v,0.) if c['tail_failures']==0 and np.all(ds[:3]<=0) else 0. for c,ds,v in zip(cases,d,d[:,-1])]
 ag=dict(fit_cases=len(cases),total_steps_per_arm=2592*len(cases),changed_commands=sum(c['segments']['full']['changed'] for c in cases),cases_with_any_change=sum(c['segments']['full']['changed']>0 for c in cases),strict_passes=sum(c['strict'] for c in cases),terms_pct=dict(zip(K,pct)),perfect_case_selector_best_possible_loss_pct=float(100*sum(best)/base[:,-1].sum()),perfect_case_selector_mean_resource_comfort_and_tail_safe_best_pct=float(100*sum(bestsafe)/base[:,-1].sum()),scope='restricted hindsight best over this one plan vs parent separately per entire FIT replay; not deployable and not a bound for untested plans; no independent/official test',cases=cases)
 Path(arm+'-summary.json').write_text(json.dumps(ag,indent=2)+'\n')
 print(arm,repr({k:v for k,v in ag.items() if k not in ('cases','scope')}))
if __name__=='__main__':
 import sys
 for a in sys.argv[1:] or ['dayvalue','dose']:main(a)
