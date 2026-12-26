"""Aggregate permitted public metrics only; keep every per-tick, per-room trace private."""
from pathlib import Path
import numpy as np, json
from compare import pair,TERMS
from datetime import datetime
import argparse
CASES=('tr-count01','tr-count04','tr-count05','tr-count07')
def events(p):
    z=np.load(p.with_suffix('.private-npz.npz'),allow_pickle=False)['rooms']
    x=z[:,:,0]>0
    trace=np.load(EPISODES/p.stem/'data.npz')
    t=np.char.rstrip(trace['action_label_start'][:len(z)],'Z').astype('datetime64[D]')
    warm=np.zeros(x.shape,bool);back=warm.copy()
    for d in np.unique(t):
        span=np.where(t==d)[0]; building=x[span].any(axis=1)
        if building.any():
            i=np.flatnonzero(building)[0];warm[span[i:i+3]]=True
        for r in range(x.shape[1]):
            on=x[span,r];arr=np.flatnonzero(on&~np.r_[False,on[:-1]])
            for start in arr[1:]:back[span[start:start+3],r]=True
    error=np.maximum(0.,np.maximum(z[:,:,2]-z[:,:,1],z[:,:,1]-z[:,:,3]))
    return {k:dict(n=int((m&x).sum()),person_K_minutes=float((5*z[:,:,0]*error*m).sum()),
                     max_K=float(np.max(error[m&x],initial=0))) for k,m in [('opening15',warm),('reopening15',back)]}
def cycle(root):
 allrows=[]
 for d,name in [(root,'clock'),(root/'v2','prefix_mixture'),(root/'opener','firstroom_glide'),(root/'event','firstroom_event'),(root/'deadline','firstroom_recovery_deadline'),(root/'shift','early_heat_deferral')]:
    rows=[]
    for c in CASES:
        b=BASE/(c+'.json');p=d/b.name
        if not p.exists():continue
        r=pair(b,p);a=json.loads(p.read_bytes())
        out={k:r[k] for k in ('case','baseline','candidate','relative_pct','changed','no_added_faults','tail_failures','passes_joint')}
        out['runtime_diagnostic']={k:i for k,i in a['planner_diagnostics'].items() if k.startswith(('day_','shift_'))}
        mat=r['material_tails']['absolute'];out['material']={k:mat[k] for k in ('maximum_increase_K','new_crossing_gt_2_K','new_crossing_gt_5_K','worsened_gt_0p1_K','improved_gt_0p1_K','native_person_degree_minutes','candidate_person_degree_minutes')}
        out['boundary']={k:{'baseline':events(b)[k],'candidate':events(p)[k]} for k in ('opening15','reopening15')}
        rows.append(out)
    if not rows:continue
    a=np.mean([[r['baseline'][k] for k in TERMS] for r in rows],axis=0);b=np.mean([[r['candidate'][k] for k in TERMS] for r in rows],axis=0)
    mean=dict(zip(TERMS,100*(b/a-1)))
    summary=dict(arm=name,n=len(rows),relative_pct=mean,changed=sum(r['changed'] for r in rows),
                 tail_failures=sum(r['tail_failures'] for r in rows),joint=sum(r['passes_joint'] for r in rows),
                 added_fault_cases=sum(not r['no_added_faults'] for r in rows),cases=rows)
    allrows.append(summary);print(name,len(rows),' '.join(f'{k}={v:+.6f}%' for k,v in mean.items()),'actions',summary['changed'],'tails',summary['tail_failures'],flush=True)
 (root/'aggregate.json').write_text(json.dumps(allrows,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent-dir',type=Path,required=True);p.add_argument('--episodes',type=Path,required=True);p.add_argument('--candidate-arms-root',type=Path,required=True);a=p.parse_args()
    BASE=a.parent_dir;EPISODES=a.episodes
    cycle(a.candidate_arms_root)
