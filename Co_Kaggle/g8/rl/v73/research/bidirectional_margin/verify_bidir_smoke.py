"""Verify actual isolated bidirectional technical smoke (not training)."""
import argparse, json, math
from pathlib import Path
import numpy as np
import v73_eval as E
import v73_metrics as M
import v73_model as model
HERE=Path(__file__).resolve().parent

def metadata(view,parent,template,zero,pins):
    pins.mkdir(parents=True,exist_ok=True)
    v=model.load_checkpoint(zero,parent_sha256=E.V71_SHA);M.ensure(not np.any(v[model.HEAD_MASK]),'wrong zero head checkpoint')
    exc=v.copy();exc[model.PARAM_SLICES['room_head.b']]=[-1.,1.]
    p=pins/'relief.json';M.ensure(not p.exists(),'already frozen')
    M.write(p,model.checkpoint(exc,parent_sha256=E.V71_SHA,provenance={'kind':'untrained technical pure signed-relief bias excitation; no training/selection or score claim','room_head_bias':[-1.,1.],'resource_heads':'exact zero'}))
    q=pins/'zero-lock.json';r=pins/'relief-lock.json'
    role=E.ROLE_PINS['smoke'][0]
    E.create_run_lock(view,role,'smoke',parent,template,q,case_ids=['v73-smoke'],max_steps=144,checkpoint=zero,explicit_metadata_authorization=True)
    E.create_run_lock(view,role,'smoke',parent,template,r,case_ids=['v73-smoke'],max_steps=144,checkpoint=p,explicit_metadata_authorization=True)
    s={'scope':'previously exposed isolated V73 integration smoke, actual matched 3x144 only; no training, FIT/CAL/acceptance labels, no promotion',
       'zero_checkpoint_sha256':M.sha(zero),'relief_checkpoint_sha256':M.sha(p),'relief_theta_sha256':model.theta_digest(exc),
       'zero_lock_sha256':M.sha(q),'relief_lock_sha256':M.sha(r),'template_sha256':M.sha(template),'parent_sha256':M.sha(parent),
       'source_sha256':{**E.source_hashes(),'verifier':M.sha(__file__)},'role_sha256':M.sha(view),'max_arms':3,'max_actual_ticks':432,
       'arms':['native_v71_zero_lock','zero_head_v73_zero_lock','fixed_relief_technical_nonzero_v73_relief_lock'],
       'approval':'metadata only; launch requires root approval of literal lock hashes and source, not a FIT lock'}
    M.write(pins/'smoke-registration.json',s);print(json.dumps(s,indent=2));return

def verify(pins,run,out):
    info=M.read(pins/'smoke-registration.json')
    M.ensure(info['source_sha256']=={**E.source_hashes(),'verifier':M.sha(__file__)},'smoke source mismatch')
    rows={};traces={}
    for arm in ('native','zero','relief'):
        name='relief' if arm=='relief' else 'zero';lockfile=pins/(name+'-lock.json');sha=M.sha(lockfile);l=M.read(lockfile)
        M.ensure(sha==info[name+'_lock_sha256'],'unregistered smoke lock')
        r=M.read(run/arm/'receipt.json')
        M.ensure(r['scenario']=='v73-smoke' and r['split']=='smoke' and r['steps']==144 and not r['full_episode'] and r['run_lock_sha256']==sha and r['evaluator_source_sha256']==l['source_sha256']
            and r['source_sha256']==l['notebook_sha256']['v71' if arm=='native' else 'v73']
            and r['actual_room_label_overlap_t_plus2_checks']==142 and (arm=='native' or r['theta_sha256']==l['theta_sha256'] and r['immutable_selected_theta_checks']==144)
            and M.sha(run/arm/'trace.npz')==r['trace_sha256'],'incomplete or mismatched smoke receipt')
        rows[arm]=r
        with np.load(run/arm/'trace.npz',allow_pickle=False) as z:traces[arm]={k:np.array(z[k]) for k in z.files}
    b=rows['native'];i=rows['zero'];x=rows['relief']
    # Zero is the exact same lock; relief separately locked to frozen nonzero
    # theta. Never forge/reassign receipt IDs to use same-lock comparator.
    z=E.compare_pair(i,b,expected_lock_sha=info['zero_lock_sha256'])
    same={k:bool(np.array_equal(traces['native'][k],traces['zero'][k])) for k in traces['native']}
    M.ensure(z['exact_action_reward_room_storage_parity'] and all(same.values()) and i['terminal_inventory']==b['terminal_inventory'],'zero path not exact native')
    fields=('scenario','split','steps','configured_steps','building_group','weather_group','climate_group','seed','occupancy_seed','convection_seed','role_view_sha256','config_sha256','input_sha256','building_metadata_digest','start','end','actual_observation_occupancy_normalizer','current_room_occupancy_and_time_sha256','occupancy_and_time_sha256','actual_room_label_overlap_t_plus2_checks')
    for k in fields:M.ensure(x[k]==b[k],f'nonzero technical arm mismatched scenario/labels {k}')
    for k in ('decision_time','room_names','count_now','count_action','opening'):M.ensure(np.array_equal(traces['native'][k],traces['relief'][k]),f'nonzero technical label mismatch {k}')
    a=x['v71_storage_guard_report'];bb=b['v71_storage_guard_report'];guard=bool(not a['fault_latched'] and not a['outstanding_unverified'] and int(a['unverified_steps'])<=int(bb['unverified_steps']))
    M.ensure(guard,'new actual technical storage fault')
    delta={k:{'native':b[k],'zero':i[k],'technical_relief':x[k],'relief_minus_native':x[k]-b[k]} for k in ('loss','energy','carbon','comfort','total_raw_kwh')}
    changed=[k for k,(a1,a2) in enumerate(zip(x['action_step_sha256'],b['action_step_sha256'])) if a1!=a2]
    result={'scope':info['scope'],'zero_exact_pair':z,'zero_exact_trace_identity':same,'zero_terminal_inventory_identity':True,
            'technical_relief_actual_changed_actions':len(changed),'first_changed_action':min(changed) if changed else None,
            'technical_relief_strict_tail_differences':M.tails_no_worse(x,b,0.),'technical_relief_storage_guard_pass':guard,
            'actual_metrics':delta,'actor_diagnostics':{k:v['v73_actor_diagnostics'] for k,v in rows.items()},'terminal_inventory':{k:v['terminal_inventory'] for k,v in rows.items()},
            'receipt_sha256':{k:M.sha(run/k/'receipt.json') for k in rows},'locks':{k:info[k] for k in ('zero_lock_sha256','relief_lock_sha256')}}
    M.write(out,result);print('actual smoke report',M.sha(out),'zero parity',True,'technical changed',len(changed),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True);a=sub.add_parser('register');b=sub.add_parser('verify')
    for n in ('view','parent','template','zero','pins'):a.add_argument('--'+n,type=Path,required=True)
    for n in ('pins','run','out'):b.add_argument('--'+n,type=Path,required=True)
    q=p.parse_args()
    if q.cmd=='register':metadata(q.view,q.parent,q.template,q.zero,q.pins)
    else:verify(q.pins,q.run,q.out)
