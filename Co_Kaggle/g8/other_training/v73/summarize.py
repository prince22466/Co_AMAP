"""Aggregate-only causal V73 paired actual simulator result."""
from pathlib import Path
import math
import numpy as np
import v73_metrics as M
from benchmark import CASES,N,SOFT,HERE
from tail_detail import detail,verify_tail_metric

def load(c,a):return M.read(HERE/f'result-{c}-{a}.json')
def pct(a,b):return 100.*(a-b)/b if b else None
def terms(z):return {k:float(z[k]) for k in ('loss','energy','carbon','comfort')}
def short_tail(z):return {k:z[k] for k in ('cold_steps','hot_steps','over_2K','over_5K','worst_cold_K','worst_hot_K','degree_minutes','person_degree_minutes')}
def read_room(c,a):
    with np.load(HERE/f'result-{c}-{a}.private-npz.npz',allow_pickle=False) as x:
        return x['rooms'].copy(),x['room_names'].copy()

def pair(base,candidate):
    M.ensure(base['steps']==candidate['steps']==N and base['prereg_sha256']==candidate['prereg_sha256']==SOFT
             and base['source_pins']==candidate['source_pins'],'paired role/source differs')
    M.ensure(base['actual_label_timeline_verified'] and candidate['actual_label_timeline_verified']
             and base['metrics']['occupancy_and_time_sha256']==candidate['metrics']['occupancy_and_time_sha256'],'actual occupancy differs')
    c=base['case'];a=base['local_step_receipts'];b=candidate['local_step_receipts']
    diff=[t for t,(x,y) in enumerate(zip(a,b)) if x['action']!=y['action']]
    target=[t for t,y in enumerate(b) if y['planner_targets']>0]
    no_new_faults=all(not(y['storage_fault'] and not x['storage_fault']) and not(y['outstanding'] and not x['outstanding'])
                      for x,y in zip(a,b))
    # No divergence from V72 before first selected planner target change;
    # V71 is a different occupancy model, so parity isn't expected there.
    cold=None
    if base['arm']=='v72' and candidate['arm']=='v73':
        first=target[0] if target else N
        cold=all(x['action']==y['action'] and x['observation']==y['observation'] for x,y in zip(a[:first],b[:first]))
        M.ensure(cold,'V73 changed native action path before selected planner intent')
    B,names=read_room(c,base['arm']);O,names1=read_room(c,candidate['arm'])
    M.ensure(B.shape==O.shape and B.shape[0]==N and B.shape[2]==4 and np.isfinite(B).all() and np.isfinite(O).all(),
             'invalid actual room temperature receipts')
    M.ensure(np.array_equal(names,names1) and np.array_equal(B[:,:,[0,2,3]],O[:,:,[0,2,3]]),'actual count/bounds differ')
    mat={k:detail(B,O,np.ones(N,bool),k) for k in ('cold','hot','absolute')}
    z0={k:detail(B,B,np.ones(N,bool),k) for k in ('cold','hot','absolute')}
    verify_tail_metric(mat,candidate['metrics']['room_tail']);verify_tail_metric(z0,base['metrics']['room_tail'])
    m0,m1=terms(base['metrics']),terms(candidate['metrics'])
    tf=M.tails_no_worse(candidate['metrics'],base['metrics'])
    joint=bool(diff and no_new_faults and not tf and m1['loss']<m0['loss']
           and all(m1[k]<=m0[k] for k in ('energy','carbon','comfort')))
    if candidate['arm']=='v73':
        M.ensure(candidate['own_history_action_checks']>0 and candidate['own_history_previous_checks']>0,
                 'candidate prior actual action state unverified')
        M.ensure(candidate['first_intent_step'] is None or candidate['first_intent_step']>=3*288,
                 'impossible cold start support')
    return dict(case=c,baseline_arm=base['arm'],candidate_arm=candidate['arm'],native=m0,candidate=m1,
        relative_change_pct={k:pct(m1[k],m0[k]) for k in m0},changed_actions=len(diff),
        changed_at_selected_planner_target_steps=len(set(diff)&set(target)),
        first_action_change=diff[0] if diff else None,first_target_change=target[0] if target else None,
        cold_prefix_to_first_target_exact_vs_v72=cold,selected_target_steps=len(target),
        all_room_tail_failures=len(tf),native_tail=short_tail(base['metrics']['room_tail']),candidate_tail=short_tail(candidate['metrics']['room_tail']),
        native_opening_tail=short_tail(base['metrics']['opening_tail']),candidate_opening_tail=short_tail(candidate['metrics']['opening_tail']),
        material=mat,no_added_storage_faults=no_new_faults,native_storage_checks=base['issued_tank_checks'],
        candidate_storage_checks=candidate['issued_tank_checks'],exact_actual_occupancy=True,
        terminal_native=base['terminal'],terminal_candidate=candidate['terminal'],
        native_raw_kwh=base['meters'],candidate_raw_kwh=candidate['meters'],
        planner_diagnostics=candidate['planner_diagnostics'],v72_diagnostics=candidate['v72_diagnostics'],
        intent_supported_steps=candidate['intent_supported_steps'],intent_positive_room_steps=candidate['intent_positive_room_steps'],
        first_intent_step=candidate['first_intent_step'],maximum_complete_history_days=candidate['maximum_complete_history_days'],
        own_history_action_checks=candidate['own_history_action_checks'],own_history_previous_checks=candidate['own_history_previous_checks'],
        qualifies_joint=joint,notebook_sha256=candidate['notebook_sha256'],elapsed_s=candidate['elapsed_s'])

def main():
    a=load(CASES[0],'v72');d=load(CASES[0],'disabled')
    M.ensure(a['metrics']==d['metrics'] and a['local_step_receipts']==d['local_step_receipts'] and a['meters']==d['meters']
             and a['v72_diagnostics']==d['v72_diagnostics'] and a['own_history_action_checks']==d['own_history_action_checks'],
             'disabled candidate not exact native V72')
    rows=[];receipts={}
    for c in CASES:
        b=load(c,'v71');v=load(c,'v72');p=load(c,'v73')
        M.ensure(b['native_archive_action_checks']==N,'historical V71 actual commands not reproduced')
        rows.extend([pair(v,p),pair(b,p),pair(b,v)])
        receipts[c]={z['arm']:dict(notebook_sha256=z['notebook_sha256'],actual_count_timeline_sha256=z['metrics']['occupancy_and_time_sha256'],
                        action_sha256=z['metrics']['action_sha256'],reward_sha256=z['metrics']['reward_sha256'],
                        native_archive_action_checks=z['native_archive_action_checks'],own_history_action_checks=z['own_history_action_checks'],
                        own_history_previous_checks=z['own_history_previous_checks'],elapsed_s=z['elapsed_s']) for z in (b,v,p)}
    summary={}
    for base,cand in (('v72','v73'),('v71','v73'),('v71','v72')):
        r=[x for x in rows if x['baseline_arm']==base and x['candidate_arm']==cand]
        a0={k:M.fsum(x['native'][k] for x in r)/len(r) for k in r[0]['native']}
        a1={k:M.fsum(x['candidate'][k] for x in r)/len(r) for k in a0}
        summary[f'{cand}_vs_{base}']=dict(native=a0,candidate=a1,relative_change_pct={k:pct(a1[k],a0[k]) for k in a0},
            qualifying_cases=sum(x['qualifies_joint'] for x in r),all_cases_qualify=all(x['qualifies_joint'] for x in r),
            total_changed_actions=sum(x['changed_actions'] for x in r),total_direct_target_steps=sum(x['selected_target_steps'] for x in r),
            total_changed_at_target_steps=sum(x['changed_at_selected_planner_target_steps'] for x in r),
            total_supported_steps=sum(x['intent_supported_steps'] for x in r),total_tail_failures=sum(x['all_room_tail_failures'] for x in r),
            all_no_new_storage_faults=all(x['no_added_storage_faults'] for x in r))
    M.write(HERE/'aggregate.json',dict(scope='Known-FIT only actual causal V73 engineering benchmark; default soft readiness on exact V72. No true future occupancy runtime, no independent or competition qualification. No score retuning.',
        protocol_sha256=SOFT,source_hashes={x:M.sha(HERE/x) for x in ('benchmark.py','planner_overlay.py','causal_profile.py','build_notebook.py','summarize.py','tail_detail.py')},
        disabled_exact_v72_parity=True,steps=N,cases=list(CASES),summary=summary,pairs=rows,receipts=receipts))
    for x in rows:
        print(x['case'],x['candidate_arm']+'_vs_'+x['baseline_arm'],x['relative_change_pct'],
              'changed',x['changed_actions'],'target',x['selected_target_steps'],'tail',x['all_room_tail_failures'],x['qualifies_joint'])
    print(summary)
if __name__=='__main__':main()
