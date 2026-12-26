"""Data-only replay of locally retained actual FIT anchor/fork evidence.

No simulator, training, calibration, final data, publication, or new sampling.
"""
from pathlib import Path
import argparse,math
import numpy as np
import reviewed_forks as R
import collect_contextual as C
import v73_eval as E
import v73_metrics as M
HERE=Path(__file__).resolve().parent
def verify_trace(folder,q):
    with np.load(Path(folder)/'trace.npz',allow_pickle=False) as t:
        a=t['final_continuous_action'];d=t['final_discrete_action'];y=t['weighted_terms'];st=q['steps']
        M.ensure(a.dtype==np.float32 and d.dtype==np.int32 and len(a)==len(d)==st and np.isfinite(a).all() and np.all(abs(a)<=1.) and np.all((d==0)|(d==1)),'illegal actual command')
        ids=[E.actual_command_hash({'continuous_action':x,'discrete_action':z}) for x,z in zip(a,d)]
        M.ensure(ids==q['action_step_sha256'],'actual emitted action trace differs')
        M.ensure(y.shape==(st,3) and np.isfinite(y).all(),'actual weighted terms missing')
        for j,k in enumerate(M.METRIC_KEYS):
            s=0.
            for value in y[:,j]:s+=float(value)
            M.ensure(s/st==q[k],f'official actual component differs {k}')
        return st
def verify(anchor,forks,review_lock,out):
    A=Path(anchor);F=Path(forks);L=M.read(review_lock);Z=M.read(A/'fork-plan.json');p=R.validate_plans(Z)
    M.ensure(M.sha(A/'fork-plan.json')==R.PLAN_SHA and M.sha(A/'anchor-parity.json')==R.PARITY_SHA and L['source_sha256']==R.review_source_pins(),'historical plan/source pins differ')
    M.ensure(Z['plans']==C.select_plans(A/'anchors') and Z['native_anchor_sha256']=={c:M.sha(A/'anchors'/c/'receipt.json') for c in C.CASES} and Z['causal_menu_sha256']=={c:M.sha(A/'anchors'/c/'causal-menu.json') for c in C.CASES},'frozen causal-only sampling inconsistent')
    ticks=0;rows=[]
    for c in C.CASES:
        d=A/'anchors'/c;r=C.load_receipt(d);ticks+=verify_trace(d,r)
    for x in p:
        d=A/'anchors'/x['case'];f=F/R.plan_tag(x);a=C.load_receipt(d);r=C.load_receipt(f);ticks+=verify_trace(f,r)
        rows.append(R.reviewed_qualification(a,r,x,d,f))
    actual=M.read(F/'result.json');M.ensure(actual['rows']==rows and actual['review_lock_sha256']==M.sha(review_lock),'reviewed actual result differs')
    good=[x for x in rows if x['qualified_meaningful_joint']]
    M.ensure(len(good)==actual['qualified'] and ticks==actual['total_actual_ticks']==(4+len(p))*R.STEPS,'qualified counts/tick budget mismatch')
    z={'scope':'data-only exact replay from original local actual traces/receipts, no simulator or fit, no CAL/final access',
       'review_lock_sha256':M.sha(review_lock),'anchor_parity_sha256':R.PARITY_SHA,'frozen_plan_sha256':R.PLAN_SHA,
       'actual_result_sha256':M.sha(F/'result.json'),'actual_legal_scored_ticks':ticks,'anchors':4,'forks':len(p),
       'meaningful_joint_qualified':actual['qualified'],'qualified_geometry_groups':actual['qualified_layout_count'],'qualified_climates':actual['qualified_climate_count'],
       'enough_support_for_separate_fit_review':actual['enough_support_for_separate_fit_review'],
       'all_fork_actual_prefix_menu_storage_tie_exact':all(x['reviewed_actual_storage_tie']['exact_storage_tie'] for x in rows),
       'all_fork_modeled_delivered_OA_verified':all(x['modeled_delivered_outdoor_air']['verified'] for x in rows),
       'actual_fork_action_changed_count':sum(x['actual_intervention_different_gateway_action'] for x in rows),
       'raw_traces_publication':'retained locally only; no raw archive upload or encoding'}
    M.write(out,z);print(M.sha(out),z)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--anchor',type=Path,required=True);p.add_argument('--forks',type=Path,required=True);p.add_argument('--review-lock',type=Path,default=HERE/'reviewed-fork-lock.json');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    verify(a.anchor,a.forks,a.review_lock,a.out)
