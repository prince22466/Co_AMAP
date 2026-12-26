"""Independent data-only formula audit of contextual actual result.

No collector/reviewed driver import, simulator, fit, altered receipts,
CAL/final data, or raw artifact publication. Independently reconstruct
post-intervention denominator and model delivered OA from local traces,
source-backed exact recirculation action normalization and actual post-step
device readouts. Keep full vs continuation metrics distinctly labeled.
"""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
EXPECTED_RESULT='237f54d4c0d571d12041a5d7422945a25f666fc57c6e39185dd4d9c6860e91bb'
EXPECTED_PLAN='fe68ad3a241f7a36debb347a8359a98ef3b8e3245e099db4fe3572b437531a95'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def action_hash(a,d):return hashlib.sha256(a.astype('<f4',copy=False).tobytes()+d.astype('<i4',copy=False).tobytes()).hexdigest()
def verify_local_trace(path,r):
    assert sha(path)==r['trace_sha256']
    with np.load(path,allow_pickle=False) as t:
        V=t['weighted_terms'];a=t['final_continuous_action'];d=t['final_discrete_action']
        assert len(a)==len(d)==r['steps'] and a.dtype==np.float32 and d.dtype==np.int32 and np.isfinite(a).all() and (abs(a)<=1.).all() and ((d==0)|(d==1)).all()
        assert [action_hash(x,y) for x,y in zip(a,d)]==r['action_step_sha256']
        for k,col in zip(('energy','carbon','comfort'),range(3)):
            # Compare original evaluator accumulation order bit for bit.
            total=0.
            for val in V[:,col]:total+=float(val)
            assert total/r['steps']==r[k]
def fsum_terms(V):return [math.fsum(map(float,V[:,i])) for i in range(3)]
def close(a,b,abs_tol=1.e-14):return math.isclose(a,b,rel_tol=1.e-11,abs_tol=abs_tol)
def audit(anchor,forks):
    A=Path(anchor);F=Path(forks);pf=A/'fork-plan.json';rf=F/'result.json'
    assert sha(pf)==EXPECTED_PLAN and sha(rf)==EXPECTED_RESULT
    P=load(pf);R=load(rf);rows=[]
    for plan,q in zip(P['plans'],R['rows']):
        c=plan['case'];step=int(plan['step']);tag=f"t{step}-a{plan['ahu']}-j{plan['candidate']}"
        aa=A/'anchors'/c;ff=F/c/tag;a=load(aa/'receipt.json');f=load(ff/'receipt.json')
        assert c==q['case'] and step==q['step'] and plan['candidate']==q['candidate']
        verify_local_trace(aa/'trace.npz',a);verify_local_trace(ff/'trace.npz',f)
        for k in ('scenario','config_sha256','input_sha256','seed','occupancy_seed','convection_seed','steps','start','end','role_view_sha256','run_lock_sha256','source_sha256','building_metadata_digest','current_room_occupancy_and_time_sha256','occupancy_and_time_sha256'):assert a[k]==f[k]
        ag=a['v73_actor_diagnostics']['policy.v73_diagnostics'];fg=f['v73_actor_diagnostics']['policy.v73_diagnostics']
        assert ag['observation_sha256'][:step+1]==fg['observation_sha256'][:step+1] and a['action_step_sha256'][:step]==f['action_step_sha256'][:step]
        si=fg['reviewed_actual_storage_tie'];assert si['actual']==si['reference']==si['raw_measured_tank_K']==si['selected_actor_ctx_tank_K'] and si['native']==si['issued']==si['anchor_emitted_native_water_target_K']==si['actual_final_emitted_water_target_K'] and si['gap']==0 and not si['modified']
        groups=fg['reviewed_actual_air_state'];room_map={room:g for g in groups for room in g['room_names']}
        with np.load(aa/'trace.npz',allow_pickle=False) as x,np.load(ff/'trace.npz',allow_pickle=False) as y:
            for k in ('decision_time','room_names','count_now','count_action','opening'):assert np.array_equal(x[k],y[k])
            for k in ('weighted_terms','room_temperature_K','reported_airflow_m3s','final_continuous_action','final_discrete_action'):assert np.array_equal(x[k][:step],y[k][:step])
            names=[str(v) for v in x['room_names']];assert set(names)==set(room_map) and len(names)==len(room_map)==sum(len(g['room_names']) for g in groups)
            X=x['weighted_terms'];Y=y['weighted_terms'];D=Y-X
            nx=math.fsum(fsum_terms(X[step:]));ny=math.fsum(fsum_terms(Y[step:]))
            assert nx>0.;post_gain=(nx-ny)/nx
            assert close(post_gain,q['post_intervention_actual_loss_relative_reduction'])
            for k,i in zip(('energy','carbon','comfort'),range(3)):assert close(math.fsum(map(float,D[step:,i])),q['post_intervention_actual_term_sum_delta'][k])
            fr=[]; direct=[]
            for i,room in enumerate(names):
                g=room_map[room];k=g['recirc_index'];j=g['run_index'];cap=g['recirc_cap']
                # Exact emitted command → published normalizer/protobuf → actual device clamp.
                def clipped(a0):return min(max(float(np.float32((np.float32(a0)+1.)*.5)),0.),float(cap))
                ar=clipped(x['final_continuous_action'][step,k]);br=clipped(y['final_continuous_action'][step,k])
                rx=int(x['final_discrete_action'][step,j]);ry=int(y['final_discrete_action'][step,j])
                assert rx==ry==g['actual_run_status'] and br==g['applied_recirculation']==g['expected_clipped_recirculation']
                ax=float(x['reported_airflow_m3s'][step,i])*(1.-ar)*rx
                by=float(y['reported_airflow_m3s'][step,i])*(1.-br)*ry
                recorded=q['modeled_delivered_outdoor_air']['rooms'][room]
                assert recorded['anchor_model_delivered_OA_m3s']==ax and recorded['fork_model_delivered_OA_m3s']==by and recorded['delta_m3s']==by-ax
                fr.append(by-ax)
            assert q['modeled_delivered_outdoor_air']['verified'] and q['modeled_delivered_outdoor_air']['all_room_model_delivered_OA_nondecrease']==all(x>=0 for x in fr)
            next_open=q['actual_complete_next_opening_steps'][0];assert next_open>step
            rr={'case':c,'step':step,'candidate':plan['candidate'],'anchor_receipt_sha256':sha(aa/'receipt.json'),'fork_receipt_sha256':sha(ff/'receipt.json'),
                'anchor_trace_sha256':a['trace_sha256'],'fork_trace_sha256':f['trace_sha256'],'actual_native_continuation_loss_sum':nx,'actual_fork_continuation_loss_sum':ny,'actual_continuation_loss_gain_percent':post_gain*100,
                'actual_full_episode_loss_gain_percent':100*(a['loss']-f['loss'])/a['loss'],
                'exact_prespecified_interval':[step,1151], 'actual_intervention_gateway_action_changed':a['action_step_sha256'][step]!=f['action_step_sha256'][step],
                'actual_native_continuation_decisions_changed_after_intervention':sum(u!=v for u,v in zip(a['action_step_sha256'][step+1:],f['action_step_sha256'][step+1:])),
                'actual_instant_term_delta_sum':dict(zip(('energy','carbon','comfort'),fsum_terms(D[step:step+1]))),
                'actual_after_instant_term_delta_sum':dict(zip(('energy','carbon','comfort'),fsum_terms(D[step+1:]))),
                'actual_before_next_opening_term_delta_sum':dict(zip(('energy','carbon','comfort'),fsum_terms(D[step+1:next_open]))),
                'actual_next_opening_term_delta_sum':dict(zip(('energy','carbon','comfort'),fsum_terms(D[next_open:next_open+12]))),
                'actual_after_next_opening_term_delta_sum':dict(zip(('energy','carbon','comfort'),fsum_terms(D[next_open+12:]))),
                'actual_raw_gas_kwh_delta':f['raw_kwh']['gas_boiler']-a['raw_kwh']['gas_boiler'],'actual_raw_electric_kwh_delta':f['raw_kwh']['electric_total']-a['raw_kwh']['electric_total'],
                'all_room_OA_verified_nondecrease':all(v>=0 for v in fr),'minimum_model_delivered_OA_delta_m3s':min(fr),'actual_OA_interval_action_step':step,
                'storage_tie_direct_verified':True,'strict_tail_failures':len(q['strict_tail_failures']),'qualified':q['qualified_meaningful_joint']}
            rows.append(rr)
    return {'scope':'independent formula reconstruction exact local trace identities, no rerun, no new data or policy/source modification',
            'actual_result_sha256':EXPECTED_RESULT,'frozen_plan_sha256':EXPECTED_PLAN,'receipt_trace_action_label_formula_verified':True,
            'definitions':'Primary gain denominator includes actual native E+C+D from intervention step t through 1151 inclusive (not full episode). Flow is official actual capped room reward airflow at same decision/step × complement of normalized protobuf f32 clipped recirc × same actual fan-run. Off AHU outdoor flow zero despite minimum VAV modeled flow. Exact actual fork device recirc and source-backed anchor recirc, actual mapping verified. No physical OA claim beyond pinned simulator.',
            'rows':rows}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--anchor',required=True,type=Path);p.add_argument('--forks',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    z=audit(a.anchor,a.forks);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(sha(a.out))
