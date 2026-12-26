"""Audit material actual occupied room-pair deviations; keep only aggregates."""
from pathlib import Path
from collections import Counter
import math
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import v73_metrics as M
from pilot import HERE,CASES,N

def load(a,b,prefix='result'):return M.read(HERE/f'{prefix}-{a}-{b}.json')
def detail(base,cand,I,which):
    # Identical actual occupancy; official score comfort bounds unchanged.
    B=base[I];C=cand[I];sel=B[:,:,0]>0
    low=B[:,:,2];high=B[:,:,3];bt=B[:,:,1];ct=C[:,:,1]
    if which=='cold':
        v0=np.maximum(0.,low-bt);v1=np.maximum(0.,low-ct)
    elif which=='hot':
        v0=np.maximum(0.,bt-high);v1=np.maximum(0.,ct-high)
    else:
        v0=np.maximum(0.,np.maximum(low-bt,bt-high));v1=np.maximum(0.,np.maximum(low-ct,ct-high))
    old=v0[sel];new=v1[sel];delta=new-old
    ulp=np.maximum(np.abs(np.spacing(bt.astype(np.float32))),np.abs(np.spacing(ct.astype(np.float32))))[sel]
    occ=B[:,:,0][sel]
    return dict(n=int(len(old)),native_violation_steps=int(np.sum(old>0.)),oracle_violation_steps=int(np.sum(new>0.)),
        worsened=int(np.sum(delta>0.)),improved=int(np.sum(delta<0.)),
        newly_violated=int(np.sum((old==0.)&(new>0.))),cleared=int(np.sum((old>0.)&(new==0.))),
        positive_le_1_temperature_ULP=int(np.sum((delta>0.)&(delta<=ulp))),
        positive_le_0p005_K=int(np.sum((delta>0.)&(delta<=.005))),
        worsened_gt_0p05_K=int(np.sum(delta>.05)),worsened_gt_0p1_K=int(np.sum(delta>.1)),
        worsened_gt_0p5_K=int(np.sum(delta>.5)),worsened_gt_1_K=int(np.sum(delta>1.)),
        improved_gt_0p05_K=int(np.sum(delta<-.05)),improved_gt_0p1_K=int(np.sum(delta<-.1)),
        improved_gt_0p5_K=int(np.sum(delta<-.5)),improved_gt_1_K=int(np.sum(delta<-1.)),
        maximum_increase_K=float(max(0.,delta.max())) if len(delta) else 0.,
        worst_native_deviation_K=float(old.max()) if len(old) else 0.,
        worst_oracle_deviation_K=float(new.max()) if len(new) else 0.,
        native_degree_minutes=float(old.sum()*5.),oracle_degree_minutes=float(new.sum()*5.),
        native_person_degree_minutes=float((old*occ).sum()*5.),oracle_person_degree_minutes=float((new*occ).sum()*5.),
        native_gt_2_K=int(np.sum(old>2.)),oracle_gt_2_K=int(np.sum(new>2.)),
        native_gt_5_K=int(np.sum(old>5.)),oracle_gt_5_K=int(np.sum(new>5.)),
        new_crossing_gt_2_K=int(np.sum((old<=2.)&(new>2.))),new_crossing_gt_5_K=int(np.sum((old<=5.)&(new>5.))))

def verify_tail_metric(q,m):
    checks={'cold_steps':q['cold']['oracle_violation_steps'],'hot_steps':q['hot']['oracle_violation_steps'],
            'over_2K':q['absolute']['oracle_gt_2_K'],'over_5K':q['absolute']['oracle_gt_5_K'],
            'worst_hot_K':q['hot']['worst_oracle_deviation_K'],'worst_cold_K':q['cold']['worst_oracle_deviation_K'],
            'degree_minutes':q['absolute']['oracle_degree_minutes'],
            'person_degree_minutes':q['absolute']['oracle_person_degree_minutes']}
    M.ensure(all(math.isclose(float(v),float(m[k]),abs_tol=1.e-8,rel_tol=0.) for k,v in checks.items()),
             'actual room outcome recalc differs from original tails')

def main():
    rows=[];strict_total=0
    for case in CASES:
        b=load(case,'native');o=load(case,'oracle-lead60')
        d0=load(case,'native','diag');d1=load(case,'oracle-lead60','diag')
        for ori,d in ((b,d0),(o,d1)):
            for k in ('metrics','meters','prefix_sha256','local_step_receipts','observation_sha256','oracle_diagnostics','terminal'):
                M.ensure(d[k]==ori[k],f'{case} passive diagnostic replay differs at {k}')
        with np.load(HERE/f'diag-{case}-native.private-npz.npz',allow_pickle=False) as x, np.load(HERE/f'diag-{case}-oracle-lead60.private-npz.npz',allow_pickle=False) as y:
            B=x['rooms'];O=y['rooms']
            M.ensure(B.shape==O.shape and B.shape[0]==N and B.shape[2]==4 and np.isfinite(B).all() and np.isfinite(O).all(),
                     'invalid actual temperature data')
            M.ensure(np.array_equal(x['room_names'],y['room_names']) and np.array_equal(B[:,:,[0,2,3]],O[:,:,[0,2,3]]),
                     'actual occupancy or comfort schedule mismatch')
            p0=b['plan']['start'];p1=b['plan']['end'];idx=np.arange(N)
            opening=np.zeros(N,bool);reopen=np.zeros(N,bool)
            for w in b['metrics']['opening_windows']:
                if w['actual_steps_recorded']==12:
                    opening[w['start_step']:w['start_step']+12]=True
                    if w['start_step']>=p1 and not np.any(reopen):
                        reopen[w['start_step']:w['start_step']+12]=True
            scopes={'all':np.ones(N,bool),'pre':idx<p0,'day':(idx>=p0)&(idx<p1),'rebound':idx>=p1,
                    'opening_hour':opening,'day_opening_hour':opening&(idx>=p0)&(idx<p1),
                    'first_rebound_opening_hour':reopen}
            agg={}
            for s,I in scopes.items():
                z={k:detail(B,O,I,k) for k in ('cold','hot','absolute')}
                z0={k:detail(B,B,I,k) for k in ('cold','hot','absolute')}
                if s=='all':
                    verify_tail_metric(z,o['metrics']['room_tail']);verify_tail_metric(z0,b['metrics']['room_tail'])
                elif s in ('pre','day','rebound'):
                    verify_tail_metric(z,o['segments'][s]['room_tail']);verify_tail_metric(z0,b['segments'][s]['room_tail'])
                agg[s]=z
            strict=M.tails_no_worse(o['metrics'],b['metrics'])
            groups=Counter(f['metric'] for f in strict)
            counts=Counter(f['scope'].split(':')[0] for f in strict)
            strict_total+=len(strict)
            rows.append(dict(case=case,strict_summary_failures=len(strict),strict_failures_by_metric=dict(groups),strict_failures_by_scope=dict(counts),
                strict_worst_temp_increase_K=max([float(f['candidate'])-float(f['baseline']) for f in strict if f['metric'].startswith('worst_')],default=0.),
                pair_outcomes=agg,identical_passive_replay=True))
    M.ensure(strict_total==76,'unexpected strict-failure count')
    pooled={}
    for s in rows[0]['pair_outcomes']:
        pooled[s]={}
        for kind in ('cold','hot','absolute'):
            details=[r['pair_outcomes'][s][kind] for r in rows]
            pooled[s][kind]={k:(max(z[k] for z in details) if k.startswith(('maximum_','worst_')) else M.fsum(z[k] for z in details))
                             for k in details[0]}
    out=dict(strict_total=76,cases=rows,pooled=pooled,
             scope='Actual occupied room t+2 score-bound/temperature pairs; exact original policies passively replayed, no new candidate/training. Decision-time segments match original pilot, not calendar billing times. Strict failures are duplicated summary metrics, not distinct room steps. Temperature differences K, degree-minutes occupied room deviations ×5 min and person-degree-minutes × actual occupancy; > threshold counts strictly greater.')
    M.write(HERE/'tail_audit.json',out)
    for s in ('all','day','rebound','first_rebound_opening_hour'):
        for k,z in pooled[s].items():print(s,k,{h:z[h] for h in ('n','worsened','positive_le_1_temperature_ULP','worsened_gt_0p05_K','worsened_gt_0p1_K','worsened_gt_0p5_K','worsened_gt_1_K','maximum_increase_K','worst_native_deviation_K','worst_oracle_deviation_K','new_crossing_gt_5_K')})

if __name__=='__main__':main()
