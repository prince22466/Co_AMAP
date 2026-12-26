"""Join existing authorized known-FIT public measurements to official score terms."""
from pathlib import Path
import math
import argparse
import numpy as np
import v73_metrics as M
from timing_fit import FIT_ONLY

HERE=Path(__file__).parent

def positive_spells(mask):
    return np.flatnonzero(mask & ~np.r_[False,mask[:-1]])

def audit(capture_index):
    reg=M.read(capture_index)
    summaries=[]
    for case in FIT_ONLY:
        matches=[a for a in reg['records'] if a['scenario']['id']==case]
        M.ensure(len(matches)==1 and matches[0]['scenario']['split']=='train','unapproved case')
        z=matches[0]
        M.ensure(z['notebook_sha256']=='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456','capture parent differs')
        npz=capture_index.parent/z['relative_npz']
        M.ensure(M.sha(npz)==z['data_sha256'],'capture hash differs')
        native=M.read(HERE/f'timing-{case}-native.json')
        M.ensure(native['fit_config_sha256']==z['scenario']['config_sha256'] and native['fit_inputs']==z['scenario']['input_hashes'],'same actual config and assets required')
        with np.load(npz,allow_pickle=False) as f:
            n=native['n'];seq=native['local_step_receipts']
            M.ensure(np.array_equal(f['action_sha'][:n],np.asarray([w['action'] for w in seq])), 'same emitted sequence required')
            M.ensure(np.array_equal(f['count_action'][:n-2],f['count_now'][2:n]),'future reward timing mapping differs')
            i=list(f['feature_names']);j=list(f['global_feature_names'])
            temps=f['X'][:n,:,i.index('measured_K')].astype(float)
            valid=f['X_valid'][:n,:,i.index('measured_K')] & np.isfinite(temps)
            g=f['global_X'][:n]
            lo=g[:,j.index('comfort_low_K')]
            hi=g[:,j.index('comfort_high_K')]
            comfort=valid & (temps>=lo[:,None]) & (temps<=hi[:,None])
            occ=f['count_now'][:n]
            schedule=f['raw_schedule'][:n]
            frame=(schedule[:,0]==0.) & (schedule[:,1]==1.) & (g[:,j.index('headcount_gateway')]==0.)
            found=[]
            for a in positive_spells(frame):
                # Prevent a left-censored scenario beginning in a schedule window.
                if a<1 or a+12>=n:continue
                windows=[w for w in native['metrics']['opening_windows'] if w['start_step']+2>=a and f['decision_time'][w['start_step']+2][:10]==f['decision_time'][a][:10] and w['actual_steps_recorded']==12]
                if not windows:continue
                start=windows[0]['start_step']+2
                end=start+11
                if end>=n:continue
                M.ensure(np.count_nonzero(occ[start])>0,'reward opening occupancy alignment failed')
                first_hour_relevance=np.any(occ[start:end+1]>0,axis=0)
                cohort=first_hour_relevance & ~comfort[a] & valid[a]
                ready=[]
                for room in np.flatnonzero(cohort):
                    vals=comfort[a:end+1,room]
                    first=np.flatnonzero(vals[:-2] & vals[1:-1] & vals[2:])
                    ready.append(int(a+first[0]) if len(first) else None)
                monetary_end=(max(ready) if ready and all(x is not None for x in ready) else end)
                # Overlay score intervals end at decision+2. Count issued
                # actions at/after anchor whose actual scored interval ends
                # no later than recovery endpoint.
                s=[w['loss_terms'] for w in seq[a:max(a,monetary_end-1)]] if ready else []
                early_rebounded=sum(
                    r is not None and r<=start and
                    np.any((occ[start:end+1,room]>0) & (~comfort[start:end+1,room]) & valid[start:end+1,room])
                    for r,room in zip(ready,np.flatnonzero(cohort)))
                found.append(dict(early_ready_but_later_occupied_violation_rooms=int(early_rebounded),anchor=int(a),actual_open_delay_min=int(5*(start-a)),
                    target_room_count=int(cohort.sum()),initial_invalid_relevant=int(np.sum(first_hour_relevance & ~valid[a])),
                    observed_time_to_sustained_band_min=[int(5*(r-a)) if r is not None else None for r in ready],
                    right_censored_rooms=ready.count(None),
                    qualifying_rooms_ready_before_opening=sum(r is not None and r<=start for r in ready),
                    terminal_unit_min=int(5*(monetary_end-a)) if ready else None,
                    energy_carbon_terms_issued_window={k:float(math.fsum(w[k] for w in s)) for k in ('energy','carbon')} if ready else None))
            summaries.append(dict(case=case,cap_n=n,safe_source_pins=True,opening_records=found))
    report=dict(summary=summaries,scope='Actual observed native V71 time-to-sustained comfort (first three consecutive in-band five-minute samples) for rooms initially out of band and occupied in the first actual opening hour. Start first causal vacant raw-schedule preopening frame; actual opening labels only select matched evaluation windows and retrospective room strata. Censor if not observed by end of opening hour. Report whole-building official normalized weighted energy/carbon terms from issued steps with complete elapsed billing interval, not per-room cost, raw kWh, incremental preheat or counterfactual action-value. No exact native steps_needed archive. No new simulator calls or training.')
    M.write(HERE/'recovery_label_aggregate.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture_index',type=Path);audit(p.parse_args().capture_index)
