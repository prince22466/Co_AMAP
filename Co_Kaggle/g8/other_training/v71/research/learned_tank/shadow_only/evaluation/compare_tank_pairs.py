"""Read-only comparison of all complete preregistered paired prefix receipts.
No partial-score selection, no changing thresholds after outcomes.
"""
import argparse,hashlib,json,math
from pathlib import Path
KEYS=('cold_steps','hot_steps','worst_cold_K','worst_hot_K')

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def regressions(b,c,scope):
    assert set(b)==set(c),f'{scope} room identities differ'
    violations=[]
    for room in sorted(b):
        assert b[room]['occupied_room_steps']==c[room]['occupied_room_steps'],f'{scope} {room} occupancy differs'
        for metric in KEYS:
            x,y=b[room][metric],c[room][metric]
            assert math.isfinite(x) and math.isfinite(y)
            if y>x:violations.append(dict(scope=scope,room=room,metric=metric,base=x,candidate=y,delta=y-x))
    return violations

def individual_opening_regressions(b,c):
    assert set(b)==set(c)
    out=[]
    for room in sorted(b):
        assert [x['start_step'] for x in b[room]]==[x['start_step'] for x in c[room]],f'{room} opening times differ'
        for x,y in zip(b[room],c[room]):
            out.extend(regressions({room:x['metrics']},{room:y['metrics']},f'individual-opening-step{x["start_step"]}'))
    return out

def evaluate_pair(b,c):
    assert b['case']==c['case'] and b['steps']==c['steps'] and b['start']==c['start'] and b['end']==c['end']
    assert b['occupancy_and_time_sha256']==c['occupancy_and_time_sha256'],'paired occupancy differs'
    assert b['approval_lock_sha256']==c['approval_lock_sha256']
    viol=regressions(b['by_room'],c['by_room'],'full')
    viol+=regressions(b['by_room_opening'],c['by_room_opening'],'building-opening')
    viol+=individual_opening_regressions(b['by_room_individual_opening'],c['by_room_individual_opening'])
    values={k:c[k]-b[k] for k in ('loss','energy','carbon','comfort','total_raw_kwh')}
    physical={k:c['physical_thermal_sums'][k]-b['physical_thermal_sums'][k] for k in b['physical_thermal_sums']}
    end0=b['terminal_end_inventory'];end1=c['terminal_end_inventory']
    start0=b['terminal_start_inventory'];start1=c['terminal_start_inventory']
    assert start0==start1,'initial thermal inventories differ'
    terminal={k:end1[k]-end0[k] for k in ('cvs','interior_mass','tank')}
    # Conservative heating-prefix adjustment: do not call a deficit in final
    # stored sensible heat a source-heat optimization. This is a separate
    # thermal-inventory diagnostic, not official score nor efficiency claim.
    depletion=sum(max(0.,-terminal[k]) for k in terminal)
    adjusted_physical=physical['physical_source_heat_proxy_kwh']+depletion
    ledger_residual=(physical['physical_source_heat_proxy_kwh']-(
          physical['physical_raw_coil_kwh']+physical['physical_shell_kwh']+
          physical['physical_signed_inventory_delta_kwh']+physical['physical_floor_cooling_release_residual_kwh']))
    assert abs(ledger_residual)<1e-7
    g=c['storage_safety'];u=b['storage_safety']
    unsafe_names=('unprotected_active_gap_steps','unverified_steps','reference_mismatch_steps',
                  'rejected_transactions','post_quantization_rejections','cumulative_budget_exhaustions',
                  'learned_unprotected_active_gap_steps','learned_unverified_steps','learned_cumulative_overshoot_steps','learned_horizon_expiry_violations')
    unsafe={k:g.get(k,0) for k in unsafe_names}
    # require every case no regression, not compensation by another case.
    gates=dict(energy_no_higher=values['energy']<=0.,carbon_no_higher=values['carbon']<=0.,
      comfort_no_higher=values['comfort']<=0.,loss_no_higher=values['loss']<=0.,
      raw_energy_no_higher=values['total_raw_kwh']<=0.,strict_all_room_and_every_opening_no_regression=not viol,
      zero_storage_safety_violations=all(x==0 for x in unsafe.values()),
      no_adjusted_physical_heat_regression=adjusted_physical<=0.)
    return dict(case=b['case'],steps=b['steps'],base_loss=b['loss'],candidate_loss=c['loss'],
      objective_deltas=values,loss_improvement_pct=100.*(1.-c['loss']/b['loss']) if b['loss']>0. else None,
      paired_actions_exact=b['action_sha256']==c['action_sha256'],
      learned_hold_steps=int(g.get('learned_hold_steps',0)),learned_queries=int(g.get('learned_queries',0)),
      learned_supported=int(g.get('learned_supported',0)),learned_commits=int(g.get('learned_commits',0)),
      learned_commit_failures=int(g.get('learned_commit_failures',0)),
      baseline_hold_steps=int(u.get('hold_steps',0)),candidate_hold_steps=int(g.get('hold_steps',0)),
      max_learned_actual_gap_K=float(g.get('learned_max_actual_gap_K',0.)),
      peak_measured_retained_inventory_kwh=float(g.get('max_retained_inventory_kwh',0.)),
      max_actual_learned_cumulative_overshoot_K=float(g.get('learned_max_cumulative_overshoot_K',0.)),
      active_gate_counts=unsafe,room_violations=viol,gates=gates,strict_case_no_regression=all(gates.values()),
      physical_deltas=physical,terminal_inventory_deltas=terminal,
      terminal_inventory_depletion_penalty_kwh=depletion,
      depletion_adjusted_physical_source_delta_kwh=adjusted_physical,physical_balance_ledger_residual_kwh=ledger_residual)

def evaluate_panel(pairs):
    rows=[evaluate_pair(b,c) for b,c in pairs]
    assert rows
    n=len(rows)
    means={k:math.fsum(r['objective_deltas'][k] for r in rows)/n for k in rows[0]['objective_deltas']}
    mean_base=math.fsum(r['base_loss'] for r in rows)/n
    mean_candidate=math.fsum(r['candidate_loss'] for r in rows)/n
    phys_mean=math.fsum(r['depletion_adjusted_physical_source_delta_kwh'] for r in rows)/n
    all_gates=dict(each_case_strict_no_regression=all(r['strict_case_no_regression'] for r in rows),
               aggregate_loss_lower=means['loss']<0.,aggregate_weighted_energy_lower=means['energy']<0.,
               aggregate_weighted_carbon_lower=means['carbon']<0.,
               aggregate_depletion_adjusted_physical_source_lower=phys_mean<0.,
               positive_learned_storage_action=any(r['learned_hold_steps']>0 and not r['paired_actions_exact'] for r in rows),
               no_model_commit_failure=all(r['learned_commit_failures']==0 for r in rows))
    return dict(scope='Equal-case complete preregistered research prefixes; not full official acceptance. V71 baseline is experimental not accepted.',
       case_count=n,mean_v71_loss=mean_base,mean_learned_loss=mean_candidate,
       mean_loss_improvement_pct=100.*(1.-mean_candidate/mean_base) if mean_base>0. else None,
       mean_objective_deltas=means,mean_depletion_adjusted_physical_source_delta_kwh=phys_mean,
       gates=all_gates,qualified_research_prefix=all(all_gates.values()),promote=False,cases=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--lock',required=True,type=Path);p.add_argument('--approved-eval-lock-sha',required=True)
    p.add_argument('--results',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    assert sha(a.lock)==a.approved_eval_lock_sha
    lock=json.loads(a.lock.read_bytes());pairs=[];receipts={}
    assert lock['source_hashes']['compare_tank_pairs.py']==sha(Path(__file__))
    for case in lock['case_ids']:
        matched=[]
        for arm in ('v71','learned'):
            f=a.results/case/arm/'receipt.json';r=json.loads(f.read_bytes())
            assert r['source_sha256']==lock['arm_hashes'][arm] and r['case']==case and r['arm']==arm
            assert r['steps']==lock['horizons'][case] and r['approval_lock_sha256']==a.approved_eval_lock_sha
            matched.append(r);receipts[f'{case}/{arm}']=sha(f)
        pairs.append(tuple(matched))
    result=evaluate_panel(pairs);result['lock_sha256']=a.approved_eval_lock_sha;result['receipt_sha256']=receipts
    with a.out.open('x') as f:f.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2,sort_keys=True))

if __name__=='__main__':main()
