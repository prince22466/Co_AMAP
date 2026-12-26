"""Actual bidirectional FIT pilot post-run diagnosis (no simulator, sealed roles)."""
import argparse,json,math
from pathlib import Path
import v73_metrics as M
PILOT_SHA='cdcde187ab580b7b0c004e9166a90347fcf13614740f4ea8e8be09630e37ad2e'
def diagnose(run):
 root=Path(run);M.ensure(M.sha(root/'pilot_result.json')==PILOT_SHA,'wrong frozen results')
 p=M.read(root/'pilot_result.json');base={c:M.read(root/'v71'/c/'receipt.json') for c in ('tr01','tr02','tr04','tr-transfer02')}
 rows=[];counts=dict(loss_lower=0,joint_EC_lower=0,joint_ECL_lower=0,joint_ECL_lower_D_nonincrease=0,strict_joint=0,zero_tail_regressions=0,opening_tail_safe=0)
 names=('loss','energy','carbon','comfort','total_raw_kwh')
 for trial in p['trials']:
    l=trial['label']
    for z in trial['metrics']['cases']:
        c=z['scenario'];b=base[c];a=M.read(root/l/c/'receipt.json');d=z['delta']
        counts['loss_lower']+=int(d['loss']<0);both=d['energy']<0 and d['carbon']<0;counts['joint_EC_lower']+=int(both)
        joint=both and d['loss']<0;counts['joint_ECL_lower']+=int(joint);counts['joint_ECL_lower_D_nonincrease']+=int(joint and d['comfort']<=0)
        counts['strict_joint']+=int(z['candidate_strict_paired_gate']);fails=z['strict_tail_failures']
        counts['zero_tail_regressions']+=int(not fails);opening=[x for x in fails if x['scope'].startswith('opening')]
        counts['opening_tail_safe']+=int(not opening)
        row={'trial':l,'case':c,'actual_changed_actions':z['changed_gateway_actions'],'actual_weighted_term_delta':d,
             'relative_delta_percent':{k:100*d[k]/b[k] if b[k] else None for k in names},
             'strict_tail_failure_count':len(fails),'opening_tail_failure_count':len(opening),'new_over5K_count_failures':sum(x['metric']=='over_5K' for x in fails),
             'actual_target_resource_diagnostics':a['v73_actor_diagnostics']['policy.v73_statistics'],
             'raw_kwh_delta_by_device':{k:a['raw_kwh'][k]-b['raw_kwh'][k] for k in a['raw_kwh']},
             'candidate_storage_modified_ticks':a['storage_modified_ticks'],'native_storage_modified_ticks':b['storage_modified_ticks'],
             'candidate_retained_inventory_once_kWh_proxy':a['v71_storage_guard_report']['held_inventory_once_kwh'],'native_retained_inventory_once_kWh_proxy':b['v71_storage_guard_report']['held_inventory_once_kwh'],
             'candidate_terminal_inventory':a['terminal_inventory'],'native_terminal_inventory':b['terminal_inventory'],
             'actual_paired_phase_terms':trial['paired_actual_phase_terms'][c]}
        rows.append(row)
 st={k:sum(r['actual_target_resource_diagnostics'].get(k,0) for r in rows) for k in sorted({k for r in rows for k in r['actual_target_resource_diagnostics']})}
 return {'scope':'24 observed trial×case comparisons only; all FIT, no future or independent role, paired whole trajectories not isolated action causality',
         'source_pilot_sha256':PILOT_SHA,'individual_joint_counts':counts,'native_summary':{k:{'loss':v['loss'],'weighted_ECD':v['loss_components'],'raw_kWh':v['raw_kwh'],'complete_openings':v['complete_opening_windows']} for k,v in base.items()},
         'actor_counters_all_24_candidate_trajectories':st,'comparisons':rows,
         'interpretation':'No positive jointly E/C/L/D safe label to learn from global margin trajectories. tr04 gas/weighted-carbon variability occurs mainly after first actual opening; native retention once inventory proxy .00170kWh is far smaller than multi-kWh boiler differences, not evidence that losing retention caused them. Whole trajectory mode/thermal coupling, not isolated single-action attribution. Stop per prereg.'}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();q=diagnose(a.run);M.write(a.out,q);print(M.sha(a.out),q['individual_joint_counts'])
