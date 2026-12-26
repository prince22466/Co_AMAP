"""Aggregate-only comparison against original actual V72/V73 nine-day receipts."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import v73_metrics as M
CASES=('tr-count01','tr-count04','tr-count05','tr-count07')
TERMS=('loss','energy','carbon','comfort')
def read(p):return json.loads(Path(p).read_text())
def pct(a,b):return 100*(b/a-1) if a else None
def terms(z):return {k:float(z['metrics'][k]) for k in TERMS}
def archive(root,c,arm):
    return root/(f'result-{c}-v72.json' if arm=='v72' else f'{c}.json')
def compare(q,p):
    a,b=read(q),read(p)
    assert a['steps']==b['steps']==2592
    assert a['metrics']['occupancy_and_time_sha256']==b['metrics']['occupancy_and_time_sha256']
    assert a['source_pins']==b['source_pins']
    assert a['actual_label_timeline_verified'] and b['actual_label_timeline_verified']
    x,y=a['local_step_receipts'],b['local_step_receipts']
    diff=[i for i,(r,s) in enumerate(zip(x,y)) if r['action']!=s['action']]
    active=[i for i,s in enumerate(y) if s['planner_targets']>0]
    with np.load(q.with_suffix('.private-npz.npz'),allow_pickle=False) as za,np.load(p.with_suffix('.private-npz.npz'),allow_pickle=False) as zb:
        z1,z2=za['rooms'],zb['rooms']
        assert np.array_equal(za['room_names'],zb['room_names'])
        assert np.array_equal(z1[:,:,[0,2,3]],z2[:,:,[0,2,3]])
        def dev(r):return np.where(r[:,:,0]>0,np.maximum(0.,np.maximum(r[:,:,2]-r[:,:,1],r[:,:,1]-r[:,:,3])),0.)
        d1,d2=dev(z1),dev(z2)
        max_deterioration=float(np.max(d2-d1));new_over2=int(np.count_nonzero((d2>2)&(d1<=2)))
        actual_rooms_exact=bool(np.array_equal(z1,z2))
    t0,t1=terms(a),terms(b)
    tails=M.tails_no_worse(b['metrics'],a['metrics'])
    nofault=all(not(s['storage_fault'] and not r['storage_fault']) and not(s['outstanding'] and not r['outstanding']) for r,s in zip(x,y))
    coldprefix=all(r['action']==s['action'] and r['observation']==s['observation'] for r,s in zip(x[:active[0] if active else len(y)],y))
    qual=bool(diff and nofault and not tails and t1['loss']<t0['loss'] and all(t1[k]<=t0[k] for k in TERMS[1:]))
    return dict(case=b['case'],baseline=t0,candidate=t1,delta_pct={k:pct(t0[k],t1[k]) for k in TERMS},
                exact_all_metrics=a['metrics']==b['metrics'],exact_all_raw_meters=a['meters']==b['meters'],
                exact_observation_digest=a['observation_sha256']==b['observation_sha256'],exact_room_trace=actual_rooms_exact,
                changed_actions=len(diff),direct_candidate_steps=len(active),changed_at_direct_steps=len(set(diff)&set(active)),
                max_paired_occupied_excursion_increase_K=max_deterioration,new_occupied_over_2K=new_over2,
                strict_tail_failures=len(tails),no_new_storage_faults=nofault,qualifies_joint=qual,cold_prefix_exact=coldprefix,
                baseline_meters=a['meters'],candidate_meters=b['meters'],baseline_room_tail=a['metrics']['room_tail'],
                candidate_room_tail=b['metrics']['room_tail'],baseline_opening_tail=a['metrics']['opening_tail'],
                candidate_opening_tail=b['metrics']['opening_tail'],first_action_change=diff[0] if diff else None,
                first_candidate_step=active[0] if active else None,actual_step_checks=b['steps'],
                actual_action_history_checks=b['own_history_action_checks'],actual_tank_transaction_checks=b['issued_tank_checks'])
def run(roots,v72,v73,out):
    summary={}
    for root in roots:
        data={c:read(root/f'result-{c}-service.json') for c in CASES}
        d={'by_case':{},'sum_planner_diagnostics':{},'source_sha256':{},'actuation_audit':{}}
        for c,r in data.items():
            d['by_case'][c]=r['planner_diagnostics']
            for k,v in r['planner_diagnostics'].items():
                d['sum_planner_diagnostics'][k]=d['sum_planner_diagnostics'].get(k,0)+v
            if 'actuation_audit' in r:d['actuation_audit'][c]=r['actuation_audit']
        for k in ('marginal_overlay.py','build.py','benchmark.py','benchmark_audit.py','audit_actuation.py','service.ipynb','service.build.json','protocol_round2.json','protocol_round3.json','test_service.py'):
            if (root/k).exists():d['source_sha256'][k]=M.sha(root/k)
        for label,base in [('v72',v72),('v73',v73)]:
            p=[compare(archive(base,c,label),root/f'result-{c}-service.json') for c in CASES]
            a={k:float(np.mean([x['baseline'][k] for x in p])) for k in TERMS}
            b={k:float(np.mean([x['candidate'][k] for x in p])) for k in TERMS}
            d[label]=dict(baseline=a,candidate=b,relative_change_pct={k:pct(a[k],b[k]) for k in TERMS},
                          changed_actions=sum(r['changed_actions'] for r in p),
                          direct_candidate_steps=sum(r['direct_candidate_steps'] for r in p),
                          strict_tail_failures=sum(r['strict_tail_failures'] for r in p),
                          qualifying_cases=sum(r['qualifies_joint'] for r in p),
                          all_exact_action_and_reward_parity=all(r['exact_all_metrics'] and r['changed_actions']==0 and r['exact_observation_digest'] for r in p),
                          rows=p)
        # Reconstruct the Fairbanks matched state at first historic V73 divergence.
        c=CASES[0];a=read(archive(v72,c,'v72'));b=read(archive(v73,c,'v73'));r=data[c]
        xa,xb,xc=(z['local_step_receipts'] for z in (a,b,r))
        t=next(i for i,(u,v) in enumerate(zip(xa,xb)) if u['action']!=v['action'])
        d['fairbanks_matched_state']={'original_v73_first_divergence':t,
          'native_v72_prefix_and_causal_observation_matched':all(u['action']==v['action'] and u['observation']==v['observation'] for u,v in zip(xa[:t],xc[:t])) and xa[t]['observation']==xc[t]['observation'],
          'candidate_action_equals_v72':xa[t]['action']==xc[t]['action'],
          'candidate_action_equals_v73':xb[t]['action']==xc[t]['action']}
        summary[root.name]=d
    out.write_text(json.dumps({'scope':'Actual known FIT only; four paired 9-day episodes per round. No raw action, room, reward traces or oracle data included. Negative no-activation is not an optimization claim.','rounds':summary},sort_keys=True,indent=2,allow_nan=False)+'\n')
    for k,d in summary.items():
        print(k,d['sum_planner_diagnostics'])
        for a in ('v72','v73'):print(a,d[a]['relative_change_pct'],d[a]['changed_actions'],d[a]['qualifying_cases'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=Path,nargs='+',required=True);p.add_argument('--v72',type=Path,required=True);p.add_argument('--v73',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.rounds,a.v72,a.v73,a.out)
