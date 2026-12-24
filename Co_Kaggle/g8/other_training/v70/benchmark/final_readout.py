"""Generate a human-sized diagnostic only from a successfully audited entire frozen panel."""
import argparse
import json
from pathlib import Path
from statistics import mean
from terminal import sha


def read(d):
    completed=json.loads((d/'complete.json').read_text())
    if sha(d/'comparison.json')!=completed['comparison_sha256']:raise ValueError('Aggregate changed')
    c=json.loads((d/'comparison.json').read_text())
    if not(c['complete_locked_panel'] and c['phase']=='holdout' and c['elapsed_steps_per_episode']==8640):
        raise ValueError('Refuse to interpret a partial or non-locked panel')
    cases={}
    for i,case in enumerate(c['cases'],1):
        p=d/f'case{i}';r=json.loads((p/'v68/receipt.json').read_text());s=json.loads((p/'v70/receipt.json').read_text())
        st=json.loads((p/'v70/terminal.json').read_text()); t=json.loads((p/'terminal-vs68.json').read_text());dd=c['case_deltas'][case]['vs68']
        cases[case]={'start':r['start'],'end':r['end'],'plant':st['end']['heat_source'],
          'stock_gas_kwh':r['kwh']['gas_boiler'],'candidate_gas_kwh':s['kwh']['gas_boiler'],
          'stock_electric_kwh':r['kwh']['electric_total'],'candidate_electric_kwh':s['kwh']['electric_total'],
          'raw_energy_delta_kwh':dd['delta_total_raw_kwh'],'loss68':r['loss'],'loss70':s['loss'],
          'native_v67_v68_exact':r['shadow_67']['all_steps_exact'],'relative_loss_reduction_vs68':dd['relative_loss_reduction'],
          'action_differences':dd['actions'],'weighted_component_deltas_vs68':{k:dd['delta_'+k] for k in ('energy','carbon','comfort')},
          'room_tail_deltas_vs68':dd['room_deltas'],'stock_tank_end_K':t['base_tank_end_K'],'candidate_tank_end_K':t['candidate_tank_end_K'],
          'candidate_minus_stock_thermal_storage_kwh':t['candidate_minus_base_stored_heat_kwh'],
          'terminal_room_delta_K_range':[t['min_delta_room_K'],t['max_delta_room_K']]}
    means=c['equal_case_means']; d=c['aggregate']['vs68']
    return {'model_sha256':c['v70_sha256'],'cases':cases,'equal_case_means':means,
            'target_ceiling':c['target_ceiling_for_this_panel'],'checks':{k:v['checks'] for k,v in c['aggregate'].items()},
            'relative_loss_reductions':{k:v['relative_loss_reduction'] for k,v in c['aggregate'].items()},
            'promotion_passed':c['passes_local_holdout_target'],'changed_actions_vs68':sum(x['action_differences']['changed'] for x in cases.values()),
            'total_paired_steps':len(cases)*8640,'independent_trace_audits':len(c['independent_trace_audits']),
            'mean_raw_delta_kwh_vs68':mean(x['raw_energy_delta_kwh'] for x in cases.values()),'scope':c['scope']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(read(a.folder),indent=2,sort_keys=True,allow_nan=False)+'\n')
