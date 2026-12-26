"""Freeze outcome-blind anchors then compute aggregate-only FIT results."""
import argparse
from pathlib import Path
import v73_metrics as M
from timing_fit import FIT_ONLY, PREREG

HERE=Path(__file__).resolve().parent

def read(case,variant):
    return M.read(HERE/f'timing-{case}-{variant}.json')

def freeze():
    plans={}; censored={}
    for c in FIT_ONLY:
        a=read(c,'native');d=read(c,'discover')
        M.ensure(a['metrics']==d['metrics'] and a['observation_sha256']==d['observation_sha256'] and
                  a['local_step_receipts']==d['local_step_receipts'],f'{c}: zero-head/no-op parity failure')
        x=d['anchor']
        if x is None:
            censored[c]={'reason':'none_eligible','count':d['ready_ahu_ticks']}
        elif x['step']+2+24>=d['n']:
            # Not enough *time budget* for a two-tick change and two 12-step
            # opening windows, even if they could be consecutive. Do not query
            # actual future occupancy/reward to pick an alternate.
            censored[c]={'reason':'right_censored_budget','anchor':x,'count':d['ready_ahu_ticks']}
        else:plans[c]={'anchor':x,'ready_ticks':d['ready_ahu_ticks'],'cfg':d['fit_config_sha256']}
    path=HERE/'timing_frozen_anchors.json'
    M.write(path,dict(prereg_sha256=PREREG,plans=plans,censored=censored))
    print(M.sha(path))

def score():
    freeze_path=HERE/'timing_frozen_anchors.json'
    plans=M.read(freeze_path)
    rows=[]
    for case,z in sorted(plans['plans'].items()):
        b=read(case,'native')
        for side in ('advance','defer'):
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
            changed=[i for i in range(t,min(t+2,b['n'])) if native[i]['action']!=trial[i]['action']]
            all_changed=sum(x['action']!=y['action'] for x,y in zip(native,trial))
            only_selected=all(s['edits']==[z['anchor']['ahu']] and t<=i<t+2 for i,s in enumerate(trial) if s['edits'])
            has_edits=any(s['edits'] for s in trial)
            clean_tx=all(not (y['fault'] and not x['fault']) and not(y['outstanding'] and not x['outstanding']) for x,y in zip(native,trial))
            water_same=all(native[i]['water']==trial[i]['water'] for i in changed)
            tail_fails=M.tails_no_worse(f['metrics'],b['metrics'])
            qualifies=(prefix_equal and occupancy_equal and len(openings)>=2 and bool(changed) and only_selected and
                       has_edits and clean_tx and water_same and not tail_fails and
                       all(x<=0. for x in delta.values()) and gain>=.001)
            rows.append(dict(case=case,arm=side,anchor=t,anchor_ahu=z['anchor']['ahu'],prefix_equal=prefix_equal,
                occupancy_equal=occupancy_equal,complete_openings_after=len(openings),weighted_delta_from_anchor=delta,
                relative_loss_reduction=gain,changed_in_arm_ticks=changed,all_changed_action_steps=all_changed,
                physically_dispatched_arm=bool(changed and has_edits),no_new_storage_faults=clean_tx,
                retained_emitted_water_setpoint=water_same,tail_failures=len(tail_fails),qualified=qualifies,
                baseline_opening_weighted_terms=[w['loss_terms_sum'] for w in openings[:2]],
                arm_opening_weighted_terms=[w['loss_terms_sum'] for w in f['metrics']['opening_windows'] if w['start_step']>=t and w['actual_steps_recorded']==12][:2],
                notebook_sha256=f['notebook_sha256'], elapsed_seconds=f['wall_seconds']))
    M.write(HERE/'timing_summary.json',dict(plans=plans,plan_sha256=M.sha(freeze_path),arms=rows,
        scope='Aggregate only; all cases FIT, no training or selection using sealed rows. No production policy or broad safety guarantee.'))
    print(HERE/'timing_summary.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','score'))
    (freeze if p.parse_args().mode=='freeze' else score)()
