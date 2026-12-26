"""Usage: PYTHONPATH=<partial_service harness dir> python summarize.py BASE4 BASE5 ARM OUT [CASE ...]."""
import json,sys
from pathlib import Path
import numpy as np
from compare import pair,TERMS
p4,p5,arm,out=map(Path,sys.argv[1:5]); cases=sys.argv[5:] or ['tr-count%02d'%i for i in range(1,10)];rows=[]
for n in cases:
    base=next(p/(n+'.json') for p in (p4,p5) if (p/(n+'.json')).exists());cand=arm/(n+'.json')
    p=pair(base,cand);a,b=[json.loads(i.read_bytes()) for i in (base,cand)]
    assert b['notebook_sha256']=='31202f63f85c47e2af41ca8b5453fae104492cbab817fbc013bedf819f15bf47'
    diag={k:v for k,v in b['planner_diagnostics'].items() if k.startswith('plant_')}
    wins=lambda z:{k:sum(w['loss_terms_sum'][k] for w in z['metrics']['opening_windows']) for k in ('energy','carbon','comfort')}
    ob,oc=wins(a),wins(b)
    t=np.load(cand.with_suffix('.private-meter-npz.npz'),allow_pickle=False)['tick'];is_shift=t[:,-2]>0;expected=np.array([v['action'] for v in b['local_step_receipts']])
    assert len(t)==len(expected)==2592 and int(t[:,-2].sum())==diag.get('plant_shift_selected',0)
    spells=int(np.count_nonzero(is_shift&~np.r_[False,is_shift[:-1]]));res={k:p[k] for k in ('case','baseline','candidate','relative_pct','changed','tail_failures','no_added_faults','passes_joint','baseline_meters','candidate_meters','baseline_sha256','candidate_sha256','action_sha256','reward_sha256')}
    res.update(plant_diagnostics=diag,shift_spells=spells,predicted_displacement_mean_minutes=float(t[:,-1].sum()*5/t[:,-2].sum()) if is_shift.any() else None,opening_terms_baseline=ob,opening_terms_candidate=oc,opening_count=len(b['metrics']['opening_windows']),worst_extra_occupied_deviation_K=p['material_tails']['absolute']['maximum_increase_K'],newly_violated_occupied_room_ticks=p['material_tails']['absolute']['newly_violated']);rows.append(res)
mean=lambda k,term:float(np.mean([r[k][term] for r in rows]));bt={k:mean('baseline',k) for k in TERMS};ct={k:mean('candidate',k) for k in TERMS};mr=lambda key,k:float(sum(r[key][k] for r in rows));mb={k:mr('baseline_meters',k) for k in rows[0]['baseline_meters']};mc={k:mr('candidate_meters',k) for k in mb};otb={k:mr('opening_terms_baseline',k) for k in ('energy','carbon','comfort')};otc={k:mr('opening_terms_candidate',k) for k in otb}
r=dict(scope='Known-FIT only, 9-day closed-loop, one scenario = one vote. Lower is better. True room occupancy only consumed by evaluator after action; no holdout, Kaggle or generalization claim.',baseline_mean=bt,candidate_mean=ct,relative_pct={k:100*(ct[k]/bt[k]-1) for k in bt},baseline_meters=mb,candidate_meters=mc,pooled_source_delta_kwh={k:mc[k]-mb[k] for k in mb},opening_rel_pct={k:100*(otc[k]/otb[k]-1) for k in otb},simulator_steps=2592*len(rows),matched_baseline_steps=2592*len(rows),explicit_schedule_selections=sum(r['plant_diagnostics'].get('plant_shift_selected',0) for r in rows),changed_commands=sum(r['changed'] for r in rows),active_strict_pass_cases=sum(r['passes_joint'] for r in rows),rows=rows)
out.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n');print({k:r[k] for k in ('relative_pct','opening_rel_pct','pooled_source_delta_kwh','explicit_schedule_selections','changed_commands','active_strict_pass_cases')})
