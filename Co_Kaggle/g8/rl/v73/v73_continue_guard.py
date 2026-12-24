"""Narrow orchestration guard around the already approved immutable trainer.

Does not alter model, optimizer, perturbations, case sequence or long FIT
selection. Adds stricter early termination after completed rounds at root's
request. Opens FIT-only receipts/lock, never CAL or acceptance.
"""
from pathlib import Path
import argparse,json
import v73_train as t
import v73_model as model
import v73_metrics as M


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('repo','view','parent','template','lock','protocol','zero-checkpoint','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--approved-lock-sha',required=True);p.add_argument('--approved-protocol-sha',required=True);p.add_argument('--expected-pilot-theta-sha',required=True);p.add_argument('--root-approved-run',action='store_true');p.add_argument('--workers',type=int,default=2)
 a=p.parse_args();M.ensure(a.root_approved_run and a.workers==2 and M.sha(a.protocol)==a.approved_protocol_sha and M.sha(a.lock)==a.approved_lock_sha,'exact separate continuation approval required')
 P=M.read(a.protocol);M.ensure(P['format']==t.FORMAT and P['source_sha256']==t.protocol_sources() and P['fit_run_lock_sha256']==a.approved_lock_sha and P['train_view_sha256']==M.sha(a.view)==t.TRAIN_VIEW_SHA and P['parent_sha256']==M.sha(a.parent)==t.PARENT_SHA and P['template_sha256']==M.sha(a.template) and P['zero_checkpoint_sha256']==M.sha(a.zero_checkpoint),'source/input/lock changed')
 M.ensure(P['rounds']==list(t.ROUND_SPECS) and P['long_fit_cases']==list(t.FIT_IDS),'protocol altered')
 out=a.out.resolve();run=M.read(out/'training_run.json');s=M.read(out/'pilot_state.json');M.ensure(run['protocol_sha256']==a.approved_protocol_sha and run['lock_sha256']==a.approved_lock_sha and not s['stopped_no_signal'] and M.sha(out/'round0'/'round_result.json')==s['result_sha256'],'wrong pilot or stop')
 cp=out/'round0'/'updated-center.json';M.ensure(M.sha(cp)==s['center_sha256'],'pilot parameter bytes changed');theta=model.load_checkpoint(cp,parent_sha256=t.PARENT_SHA);M.ensure(model.theta_digest(theta)==a.expected_pilot_theta_sha,'not the approved updated pilot center')
 args={k:str(getattr(a,k).resolve()) for k in ('repo','view','parent','template','lock')};args['lock_sha']=a.approved_lock_sha
 M.write(out/'continuation_guard.json',{'trainer_sha256':M.sha(Path(t.__file__)),'guard_source_sha256':M.sha(__file__),'run_lock_sha256':a.approved_lock_sha,'protocol_sha256':a.approved_protocol_sha,'updated_pilot_theta_sha256':a.expected_pilot_theta_sha,'scope':'unchanged rounds1–3 and predeclared long-fit only; early stop no actual changes, real rank tie/zero update, new storage fault; max2 workers, no CAL or final'})
 for spec in t.ROUND_SPECS[1:]:
  theta,r=t.run_round(args,theta,spec,out/f"round{spec['round']}",a.workers)
  fault=any(q['metrics']['storage_fail_cases'] for q in r['summary'])
  tied=not r['update']['changed_parameter_count'];no_action=not r['actual_changed_actions_total']
  M.write(out/'continuation_progress.json',{'round':spec['round'],'result_sha256':M.sha(out/f"round{spec['round']}"/'round_result.json'),'updated_theta_sha256':r['updated_theta_sha256'],'actual_changed_actions':r['actual_changed_actions_total'],'storage_fault':bool(fault),'zero_update':bool(tied),'no_action':bool(no_action)})
  if fault or tied or no_action:
   M.write(out/'continuation_stopped.json',{'after_round':spec['round'],'reason':'new storage fault' if fault else 'tied real objective/no parameter update' if tied else 'zero changed gateway actions','no_calibration_started':True});print('STOP after round',spec['round'],flush=True);return
 b=out/'round3'/r['best_evaluated_trial']['checkpoint'];M.ensure(M.sha(b)==r['best_evaluated_trial']['checkpoint_sha256'],'final-round trial checkpoint changed')
 result=t.run_long(args,theta,b,out/'long-fit',a.workers)
 M.write(out/'fit_finished.json',{'long_fit_summary_sha256':M.sha(out/'long-fit'/'long_fit_result.json'),'calibration_candidates':result['viable_for_separate_calibration_review'],'no_calibration_started':True})
if __name__=='__main__':main()
