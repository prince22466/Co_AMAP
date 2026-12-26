"""Freeze outcome-blind warm-FIT anchors or emit aggregate-only matched scores."""
import argparse
from pathlib import Path
import v73_metrics as M
from cooling_fit import FIT_ONLY, PREREG

HERE=Path(__file__).resolve().parent

def read(case,variant):
    return M.read(HERE/f'cooling-{case}-{variant}.json')

def freeze():
    plans={}; censored={}
    for c in FIT_ONLY:
        a=read(c,'native');d=read(c,'discover')
        M.ensure(a['metrics']==d['metrics'] and a['observation_sha256']==d['observation_sha256'] and
                  a['local_step_receipts']==d['local_step_receipts'],f'{c}: zero-action parity failure')
        x=d['anchor']
        if x is None:
            censored[c]={'reason':'none_eligible','count':d['ready_ahu_ticks']}
        else:plans[c]={'anchor':x,'ready_ticks':d['ready_ahu_ticks'],'cfg':d['fit_config_sha256']}
    path=HERE/'cooling_frozen_anchors.json'
    M.write(path,dict(prereg_sha256=PREREG,plans=plans,censored=censored))
    print(M.sha(path))

def score():
    freeze_path=HERE/'cooling_frozen_anchors.json'
    plans=M.read(freeze_path)
    rows=[]
    for case,z in sorted(plans['plans'].items()):
        b=read(case,'native')
        for side in ('small','large'):
            f=read(case,side)
            t=z['anchor']['step']
            native=b['local_step_receipts'];trial=f['local_step_receipts']
            M.ensure(f['n']==b['n'] and b['fit_inputs']==f['fit_inputs'] and
                     b['fit_config_sha256']==f['fit_config_sha256'],'FIT scenario asset/length mismatch')
            prefix_equal=native[:t]==trial[:t] and native[t]['observation']==trial[t]['observation']
            occupancy_equal=b['metrics']['occupancy_and_time_sha256']==f['metrics']['occupancy_and_time_sha256']
            openings=[w for w in b['metrics']['opening_windows'] if w['start_step']>=t and w['actual_steps_recorded']==12]
            baseline=[M.fsum(x['loss_terms'][k] for x in native[t:]) for k in M.METRIC_KEYS]
            candidate=[M.fsum(x['loss_terms'][k] for x in trial[t:]) for k in M.METRIC_KEYS]
            delta=dict(zip(M.METRIC_KEYS,[x-y for x,y in zip(candidate,baseline)]))
            gain=(sum(baseline)-sum(candidate))/sum(baseline)
            edited=[i for i in range(len(trial)) if trial[i]['edits']]
            M.ensure(all(trial[i]['edits']==[z['anchor']['ahu']] and t<=i<t+2 for i in edited),'incorrect edit scope')
            changed=[i for i in edited if native[i]['action']!=trial[i]['action']]
            all_changed=sum(x['action']!=y['action'] for x,y in zip(native,trial))
            clean_tx=all(not (y['fault'] and not x['fault']) and not(y['outstanding'] and not x['outstanding']) for x,y in zip(native,trial))
            water_same=all(native[i]['water']==trial[i]['water'] for i in changed)
            no_local_reheat=True; oa_safe=True; sat_changed=False
            for i in changed:
                a=native[i];b1=trial[i]
                lo=z['anchor']['ahu'];hi=a['ahu_first_room'][a['ahu_first_room'].index(lo)+1]
                j=a['ahu_first_room'].index(lo)
                sat_changed |= b1['sat_commands'][j]!=a['sat_commands'][j]
                no_local_reheat &= all(r==0. for r in b1['room_valve'][lo:hi])
                oa_safe &= all(y>=x for x,y,occ in zip(a['room_oa'],b1['room_oa'],a['reward_people']) if occ>0)
            tail_fails=M.tails_no_worse(f['metrics'],b['metrics'])
            compressor_delta=M.fsum(x['compressor_kwh'] for x in trial[t:])-M.fsum(x['compressor_kwh'] for x in native[t:])
            step_compressor_delta=M.fsum(trial[i]['compressor_kwh']-native[i]['compressor_kwh'] for i in changed)
            qualifies=(prefix_equal and occupancy_equal and bool(openings) and sat_changed and oa_safe and no_local_reheat
                       and clean_tx and water_same and compressor_delta<0. and not tail_fails and
                       all(x<=0. for x in delta.values()) and gain>=.001)
            rows.append(dict(case=case,arm=side,anchor=t,anchor_ahu=z['anchor']['ahu'],prefix_equal=prefix_equal,
                occupancy_equal=occupancy_equal,complete_openings_after=len(openings),weighted_delta_from_anchor=delta,
                relative_loss_reduction=gain,changed_in_arm_ticks=changed,all_changed_action_steps=all_changed,
                emitted_sat_changed=sat_changed,observed_oa_nondecrease=oa_safe,
                no_local_actual_reheat=no_local_reheat,no_new_storage_faults=clean_tx,
                retained_emitted_water_setpoint=water_same,tail_failures=len(tail_fails),
                compressor_delta_kwh=compressor_delta,arm_tick_compressor_delta_kwh=step_compressor_delta,
                qualified=qualifies,
                baseline_opening_weighted_terms=[w['loss_terms_sum'] for w in openings[:2]],
                arm_opening_weighted_terms=[w['loss_terms_sum'] for w in f['metrics']['opening_windows'] if w['start_step']>=t and w['actual_steps_recorded']==12][:2],
                notebook_sha256=f['notebook_sha256'], elapsed_seconds=f['wall_seconds']))
    M.write(HERE/'cooling_summary.json',dict(plans=plans,plan_sha256=M.sha(freeze_path),arms=rows,
        scope='Aggregate only. Meter abs compressor matches official reward definition; delivered outdoor-air proxy is official capped reward airflow × fraction outside on applied device (no field guarantee). No production policy or broad safety guarantee.'))
    print(HERE/'cooling_summary.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','score'))
    (freeze if p.parse_args().mode=='freeze' else score)()
