"""Aggregate-only oracle day experiment; no raw planned occupancy/actions released."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import v73_metrics as M
from pilot import CASES,PROTO,HERE,N,ARMS

def load(c,a):return M.read(HERE/f'result-{c}-{a}.json')
def pct(a,b):
    return 100.*(a-b)/b if b else None
def terms(z):return {k:float(z[k]) for k in ('loss','energy','carbon','comfort')}
def relative(a,b):return {k:pct(a[k],b[k]) for k in a}
def short_tail(z):return {k:z[k] for k in ('cold_steps','hot_steps','over_2K','over_5K','worst_cold_K','worst_hot_K','degree_minutes','person_degree_minutes')}
def aggregate_meter(z):
    return {k:M.fsum(x[k] for x in z.values()) for k in next(iter(z.values()))}
def next_opening(z,end):
    w=[x for x in z['opening_windows'] if x['start_step']>=end and x['actual_steps_recorded']==12]
    M.ensure(bool(w),'no complete rebound opening')
    x=w[0]
    return dict(start=x['start_step'],weighted_losses=x['loss_terms_sum'],tail=short_tail(x['tail']))

def pair(base,candidate):
    M.ensure(base['steps']==candidate['steps']==N and base['prereg_sha256']==candidate['prereg_sha256']==PROTO
             and base['plan']==candidate['plan'] and base['actual_plan_count_checks']==candidate['actual_plan_count_checks']==288,
             'paired roles/day/plan differ')
    p0=base['plan']['start'];p1=base['plan']['end']
    a=base['local_step_receipts'];b=candidate['local_step_receipts']
    prefix=(a[:p0]==b[:p0] and a[p0]['observation']==b[p0]['observation']
            and base['prefix_sha256']==candidate['prefix_sha256'])
    occupancy=(base['actual_label_timeline_verified'] and candidate['actual_label_timeline_verified']
               and base['metrics']['occupancy_and_time_sha256']==candidate['metrics']['occupancy_and_time_sha256'])
    M.ensure(prefix and occupancy,'actual matched-prefix/occupancy parity failed')
    no_new_faults=all(not(y['storage_fault'] and not x['storage_fault'])
                    and not(y['outstanding'] and not x['outstanding']) for x,y in zip(a,b))
    changes={k:sum(a[t]['action']!=b[t]['action'] for t in rng)
             for k,rng in {'pre':range(p0),'day':range(p0,p1),'rebound':range(p1,N)}.items()}
    seg={}
    for s in ('pre','day','rebound'):
        m0,m1=terms(base['segments'][s]),terms(candidate['segments'][s])
        tail_fail=M.tails_no_worse(candidate['segments'][s],base['segments'][s])
        seg[s]=dict(native=m0,oracle=m1,relative_change_pct=relative(m1,m0),tail_failures=len(tail_fail),
                    native_tail=short_tail(base['segments'][s]['room_tail']),
                    oracle_tail=short_tail(candidate['segments'][s]['room_tail']),
                    native_raw_kwh=base['meters'][s],oracle_raw_kwh=candidate['meters'][s],
                    raw_kwh_delta={k:candidate['meters'][s][k]-base['meters'][s][k] for k in base['meters'][s]})
    m0,m1=terms(base['metrics']),terms(candidate['metrics'])
    tf=M.tails_no_worse(candidate['metrics'],base['metrics'])
    joint=bool(changes['day']>0 and no_new_faults and not tf and m1['loss']<m0['loss']
           and all(m1[k]<=m0[k] for k in ('energy','carbon','comfort')))
    return dict(case=base['case'],arm=candidate['arm'],native=m0,oracle=m1,
        relative_change_pct=relative(m1,m0),segments=seg,
        changes=changes,all_changed=sum(changes.values()),all_room_tail_failures=len(tf),
        native_tail=short_tail(base['metrics']['room_tail']),oracle_tail=short_tail(candidate['metrics']['room_tail']),
        no_added_storage_faults=no_new_faults,native_storage_checks=base['issued_tank_checks'],
        oracle_storage_checks=candidate['issued_tank_checks'],exact_prefix=prefix,exact_actual_occupancy=occupancy,
        oracle_bins_verified=288,terminal_native=base['terminal'],terminal_oracle=candidate['terminal'],
        native_raw_kwh=aggregate_meter(base['meters']),oracle_raw_kwh=aggregate_meter(candidate['meters']),
        next_opening_native=next_opening(base['metrics'],p1),next_opening_oracle=next_opening(candidate['metrics'],p1),
        oracle_diagnostics=candidate['oracle_diagnostics'],
        qualifies_joint=joint,case_day=base['plan'],notebook_sha256=candidate['notebook_sha256'],
        elapsed_s=candidate['elapsed_s'])

def main():
    baseline={c:load(c,'native') for c in CASES}
    disabled=load(CASES[0],'disabled')
    exact=baseline[CASES[0]]
    M.ensure(disabled['metrics']==exact['metrics'] and disabled['local_step_receipts']==exact['local_step_receipts']
         and disabled['meters']==exact['meters'],'disabled oracle wrapper was not action/reward parity')
    rows=[pair(baseline[c],load(c,a)) for c in CASES for a in ARMS if a.startswith('oracle-')]
    summaries={}
    for a in (x for x in ARMS if x.startswith('oracle-')):
        r=[x for x in rows if x['arm']==a]
        ag0={k:M.fsum(x['native'][k] for x in r)/len(r) for k in r[0]['native']}
        ag1={k:M.fsum(x['oracle'][k] for x in r)/len(r) for k in r[0]['oracle']}
        summaries[a]=dict(native=ag0,oracle=ag1,relative_change_pct=relative(ag1,ag0),
            qualifying_cases=sum(x['qualifies_joint'] for x in r),all_cases_qualify=all(x['qualifies_joint'] for x in r),
            total_changed=sum(x['all_changed'] for x in r),total_day_changed=sum(x['changes']['day'] for x in r),
            total_tail_failures=sum(x['all_room_tail_failures'] for x in r),
            all_no_new_storage_faults=all(x['no_added_storage_faults'] for x in r))
    qualifying=[a for a,z in summaries.items() if z['all_cases_qualify']]
    selected=min(qualifying,key=lambda a:summaries[a]['oracle']['loss'],default=None)
    # This is explicitly in-sample hindsight among tested arms, not a
    # mathematical upper bound, a trained policy, or deployable selection.
    lower={}
    for c in CASES:
        r=[x for x in rows if x['case']==c]
        best=min(r,key=lambda x:x['oracle']['loss'])
        lower[c]={'native_loss':best['native']['loss'],'best_tested_arm':best['arm'],
                  'best_tested_loss':best['oracle']['loss'],'relative_change_pct':best['relative_change_pct']['loss'],
                  'qualified':best['qualifies_joint']}
    M.write(HERE/'aggregate.json',dict(scope='Known-FIT oracle fixed day actual simulation only; exact occupancy schedule intentionally private/offline, never deployment. No hidden or independent result. Equal scenario aggregation; future weather unavailable.',
        prereg_sha256=PROTO,source_hashes={x:M.sha(HERE/x) for x in ('pilot.py','oracle_overlay.py','summarize.py')},
        disabled_exact_parity=True,scored_case_steps=N,cases=list(CASES),arms=summaries,pairs=rows,
        selected_joint_arm=selected,best_tested_per_case_hindsight_not_validated=lower))
    for c in CASES:
        for x in [r for r in rows if r['case']==c]:
            print(c,x['arm'],x['relative_change_pct'],x['changes'],x['all_room_tail_failures'],x['qualifies_joint'])
    print('aggregated',summaries,'selected',selected)

if __name__=='__main__':main()
