"""Actual rolling oracle day report; aggregate only, strict gates unchanged."""
from pathlib import Path
import math
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import v73_metrics as M
from pilot import CASES,PROTO,HERE,N
from tail_detail import detail,verify_tail_metric

def load(c,a):return M.read(HERE/f'result-{c}-{a}.json')
def previous(c,a):return M.read(HERE.parent/'oracle_day'/f'result-{c}-{a}.json')
def pct(a,b):return 100.*(a-b)/b if b else None
def terms(z):return {k:float(z[k]) for k in ('loss','energy','carbon','comfort')}
def relative(a,b):return {k:pct(a[k],b[k]) for k in a}
def short_tail(z):return {k:z[k] for k in ('cold_steps','hot_steps','over_2K','over_5K','worst_cold_K','worst_hot_K','degree_minutes','person_degree_minutes')}
def aggregate_meter(z):return {k:M.fsum(x[k] for x in z.values()) for k in next(iter(z.values()))}
def next_opening(z,end):
    w=[x for x in z['opening_windows'] if x['start_step']>=end and x['actual_steps_recorded']==12]
    M.ensure(bool(w),'no complete final rebound opening')
    x=w[0]
    return dict(start=x['start_step'],weighted_losses=x['loss_terms_sum'],tail=short_tail(x['tail']))

def read_room(c,a):
    with np.load(HERE/f'result-{c}-{a}.private-npz.npz',allow_pickle=False) as x:
        return x['rooms'].copy(),x['room_names'].copy()

def expected_delivery(z):
    p=z['plans'];arm=z['arm']
    if arm=='native':return []
    k=1 if arm=='oracle-one-day' else 3
    return [{'step':q['start'],'plan_sha256':q['day_plan_sha256']} for q in p[:k]]+[
        {'step':p[k-1]['end'],'plan_sha256':None}]

def parity_prior(c,a,z):
    old=previous(c,'native' if a=='native' else 'oracle-lead60')
    M.ensure(z['plans'][0]==old['plan'],'first prior plan digest differs')
    n=504 if a=='oracle-rolling' else 1152
    M.ensure(z['local_step_receipts'][:n]==old['local_step_receipts'][:n],
             f'{c}/{a}: prior action/observation parity differs')
    M.ensure(z['segments']['pre']==old['segments']['pre'] and z['segments']['day1']==old['segments']['day']
             and z['meters']['pre']==old['meters']['pre'] and z['meters']['day1']==old['meters']['day'],
             'previous day score/meter mismatches')
    return n

def pair(base,candidate):
    M.ensure(base['steps']==candidate['steps']==N and base['prereg_sha256']==candidate['prereg_sha256']==PROTO
             and base['plans']==candidate['plans'] and base['actual_plan_count_checks']==candidate['actual_plan_count_checks']==[288]*3,
             'paired roles/day/plan differ')
    p0=base['plans'][0]['start'];p1=base['plans'][0]['end'];p2=base['plans'][1]['end'];p3=base['plans'][2]['end']
    a=base['local_step_receipts'];b=candidate['local_step_receipts']
    prefix=(a[:p0]==b[:p0] and a[p0]['observation']==b[p0]['observation']
            and base['prefix_sha256']==candidate['prefix_sha256'])
    occupancy=(base['actual_label_timeline_verified'] and candidate['actual_label_timeline_verified']
               and base['metrics']['occupancy_and_time_sha256']==candidate['metrics']['occupancy_and_time_sha256'])
    M.ensure(prefix and occupancy,'actual matched-prefix/occupancy parity failed')
    M.ensure(candidate['delivery']==expected_delivery(candidate) and base['delivery']==[],
             'unexpected/unavailable future-day bridge delivery')
    no_new_faults=all(not(y['storage_fault'] and not x['storage_fault']) and not(y['outstanding'] and not x['outstanding'])
                      for x,y in zip(a,b))
    ranges={'pre':range(p0),'day1':range(p0,p1),'day2':range(p1,p2),'day3':range(p2,p3),'rebound':range(p3,N)}
    changes={k:sum(a[t]['action']!=b[t]['action'] for t in rng) for k,rng in ranges.items()}
    seg={}
    for s in ranges:
        m0,m1=terms(base['segments'][s]),terms(candidate['segments'][s])
        tail_fail=M.tails_no_worse(candidate['segments'][s],base['segments'][s])
        seg[s]=dict(native=m0,oracle=m1,relative_change_pct=relative(m1,m0),tail_failures=len(tail_fail),
                    native_tail=short_tail(base['segments'][s]['room_tail']),
                    oracle_tail=short_tail(candidate['segments'][s]['room_tail']),
                    native_raw_kwh=base['meters'][s],oracle_raw_kwh=candidate['meters'][s],
                    raw_kwh_delta={k:candidate['meters'][s][k]-base['meters'][s][k] for k in base['meters'][s]})
    m0,m1=terms(base['metrics']),terms(candidate['metrics'])
    tf=M.tails_no_worse(candidate['metrics'],base['metrics'])
    joint=bool(sum(changes[x] for x in ('day1','day2','day3'))>0 and no_new_faults and not tf and m1['loss']<m0['loss']
           and all(m1[k]<=m0[k] for k in ('energy','carbon','comfort')))
    # Exact actual occupied room-pair material audit from scorer.
    B,names=read_room(base['case'],'native');O,names1=read_room(base['case'],candidate['arm'])
    M.ensure(B.shape==O.shape and B.shape[0]==N and B.shape[2]==4 and np.isfinite(B).all() and np.isfinite(O).all(),
             'invalid actual room temperature receipts')
    M.ensure(np.array_equal(names,names1) and np.array_equal(B[:,:,[0,2,3]],O[:,:,[0,2,3]]),'actual count/bounds differ')
    idx=np.arange(N);scopes={'all':np.ones(N,bool)}
    scopes.update({s:(idx>=r.start)&(idx<r.stop) for s,r in ranges.items()})
    scopes['three_oracle_calendar_days']=(idx>=p0)&(idx<p3)
    reopen=next_opening(base['metrics'],p3)['start']
    scopes['first_final_rebound_opening']=(idx>=reopen)&(idx<reopen+12)
    material={}
    for s,I in scopes.items():
        z={k:detail(B,O,I,k) for k in ('cold','hot','absolute')}
        z0={k:detail(B,B,I,k) for k in ('cold','hot','absolute')}
        if s=='all':
            verify_tail_metric(z,candidate['metrics']['room_tail']);verify_tail_metric(z0,base['metrics']['room_tail'])
        elif s in ranges:
            verify_tail_metric(z,candidate['segments'][s]['room_tail']);verify_tail_metric(z0,base['segments'][s]['room_tail'])
        material[s]=z
    inventory=[]
    for p in (p0,p1,p2,p3,N):
        # Post-solve reward actual room temperatures from last previous
        # decision, no slab/tank reconstruction or energy conversion.
        v0=B[p-1,:,1];v1=O[p-1,:,1];delta=v1-v0
        inventory.append(dict(step=p,native_min_K=float(v0.min()),oracle_min_K=float(v1.min()),native_max_K=float(v0.max()),
            oracle_max_K=float(v1.max()),mean_room_delta_K=float(delta.mean()),min_room_delta_K=float(delta.min()),
            max_room_delta_K=float(delta.max()),scope='Actual post-solve room temperature proxy at boundary; slab/tank not available at each boundary.'))
    return dict(case=base['case'],arm=candidate['arm'],native=m0,oracle=m1,
        relative_change_pct=relative(m1,m0),segments=seg,material=material,day_boundary_inventory=inventory,
        changes=changes,all_changed=sum(changes.values()),all_room_tail_failures=len(tf),
        native_tail=short_tail(base['metrics']['room_tail']),oracle_tail=short_tail(candidate['metrics']['room_tail']),
        no_added_storage_faults=no_new_faults,native_storage_checks=base['issued_tank_checks'],oracle_storage_checks=candidate['issued_tank_checks'],
        exact_prefix=prefix,exact_actual_occupancy=occupancy,oracle_reference_bins_verified=864,
        day_plans=candidate['plans'],delivery=candidate['delivery'],
        terminal_native=base['terminal'],terminal_oracle=candidate['terminal'],
        native_raw_kwh=aggregate_meter(base['meters']),oracle_raw_kwh=aggregate_meter(candidate['meters']),
        next_opening_native=next_opening(base['metrics'],p3),next_opening_oracle=next_opening(candidate['metrics'],p3),
        oracle_diagnostics=candidate['oracle_diagnostics'],qualifies_joint=joint,
        notebook_sha256=candidate['notebook_sha256'],elapsed_s=candidate['elapsed_s'])

def main():
    baseline={c:load(c,'native') for c in CASES}
    disabled=load(CASES[0],'disabled-check')
    exact=baseline[CASES[0]]
    M.ensure(disabled['metrics']==exact['metrics'] and disabled['local_step_receipts']==exact['local_step_receipts']
           and disabled['meters']==exact['meters'] and disabled['delivery']==expected_delivery(disabled),
           'disabled daily bridge lacks exact parity')
    rows=[];prior_checks={}
    for c in CASES:
        b=baseline[c];one=load(c,'oracle-one-day');roll=load(c,'oracle-rolling')
        prior_checks[c]={a:parity_prior(c,a,z) for a,z in (('native',b),('oracle-one-day',one),('oracle-rolling',roll))}
        M.ensure(one['local_step_receipts'][:504]==roll['local_step_receipts'][:504]
            and one['segments']['day1']==roll['segments']['day1'],'one/day first intervention differs')
        rows.extend([pair(b,one),pair(b,roll)])
    summaries={}
    for arm in ('oracle-one-day','oracle-rolling'):
        r=[x for x in rows if x['arm']==arm]
        a0={k:M.fsum(x['native'][k] for x in r)/len(r) for k in r[0]['native']}
        a1={k:M.fsum(x['oracle'][k] for x in r)/len(r) for k in r[0]['oracle']}
        seg={}
        for s in r[0]['segments']:
            z0={k:M.fsum(x['segments'][s]['native'][k] for x in r)/len(r) for k in a0}
            z1={k:M.fsum(x['segments'][s]['oracle'][k] for x in r)/len(r) for k in a0}
            seg[s]=dict(native=z0,oracle=z1,relative_change_pct=relative(z1,z0),
                  native_over_5K=sum(x['segments'][s]['native_tail']['over_5K'] for x in r),
                  oracle_over_5K=sum(x['segments'][s]['oracle_tail']['over_5K'] for x in r))
        material={}
        for s in r[0]['material']:
            material[s]={}
            for kind in ('cold','hot','absolute'):
                vv=[x['material'][s][kind] for x in r]
                material[s][kind]={k:(max(z[k] for z in vv) if k.startswith(('maximum_','worst_')) else M.fsum(z[k] for z in vv))
                                   for k in vv[0]}
        summaries[arm]=dict(native=a0,oracle=a1,relative_change_pct=relative(a1,a0),segments=seg,material=material,
            qualifying_cases=sum(x['qualifies_joint'] for x in r),all_cases_qualify=all(x['qualifies_joint'] for x in r),
            total_changed=sum(x['all_changed'] for x in r),total_strict_tail_failures=sum(x['all_room_tail_failures'] for x in r),
            all_no_new_storage_faults=all(x['no_added_storage_faults'] for x in r))
    M.write(HERE/'aggregate.json',dict(scope='Known-FIT rolling day oracle actual simulation, fixed lead60 unchanged. Same-day perfect occupancy deliberately provided, not deployment or independent score. No future day/weather access; no optimization of parameters.',
        prereg_sha256=PROTO,source_hashes={x:M.sha(HERE/x) for x in ('pilot.py','oracle_overlay.py','summarize.py','tail_detail.py')},
        disabled_exact_parity=True,prior_replay_parity_steps=prior_checks,scored_case_steps=N,cases=list(CASES),arms=summaries,pairs=rows))
    for x in rows:print(x['case'],x['arm'],x['relative_change_pct'],x['all_room_tail_failures'],x['qualifies_joint'])
    for a,z in summaries.items():print(a,z['relative_change_pct'],z['total_strict_tail_failures'],z['qualifying_cases'],{s:q['relative_change_pct'] for s,q in z['segments'].items()})

if __name__=='__main__':main()
