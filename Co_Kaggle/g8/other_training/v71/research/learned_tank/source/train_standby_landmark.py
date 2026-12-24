"""One fixed FIT-only standby landmark residual experiment, no CAL/DEN or heat/utility training.
Use immutable already-fitted GBT/clock baselines (no refit/reselection).
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from tank_enriched_dataset import IDS,dataset_case
from tank_enriched_survival import cdf
from standby_landmark_residual import FORMAT,H,spells,observed,fit,predict,RIDGE_LAMBDA,MIN_EVT_TICKS,MIN_GROUPS
from train_enriched_survival import BLOCKED_FOLDS,CI
from train_tank_survival import metrics,macro
from tank_dataset import sha,load_json,write_json
OLD_MODEL_SHA='4193cba2fefc7961017c26ce27ed3ca676ab41d5fe55cf9b32cbd6e84ab209d8'
OLD_DIAG_SHA='0fb62073453aa7c3e09ba472d7388a658c3bb20873b8a66efa77255514a7d86c'
PRIOR_FIT_LOCK='abe63ded80aabbfd43689c4a534a8b43ee6dc3b8535a08ece6d3015dc770cfe8'

def only_standby_metrics(e,p):
    # Reuse exact censoring and horizon score implementation, but all metrics
    # here explicitly restrict to public empty/off-schedule native-idle.
    q=dict(e,idle=e['standby']);return metrics(q,p)

def mscore(rows):
    v=macro(rows);z=[v[str(h)]['public_empty_offschedule']['macro_brier'] for h in H]
    return float(np.mean([x for x in z if x is not None]))
def early(rows):
    v=macro(rows);a=[v[str(h)]['public_empty_offschedule']['threshold_counts']['0.1'] for h in (1,3,6)]
    return dict(missed_distinct_exact_lead_events=sum(q['missed_distinct_exact_lead_events'] for q in a),false_positive_anchors=sum(q['false_positive_anchors'] for q in a))
def gate_table(rows):
    scores={k:mscore(v) for k,v in rows.items()};e={k:early(v) for k,v in rows.items()}
    # Before model fitting: strict Brier improvements vs the frozen main tree,
    # native recurrence, and clock/weather baseline in BOTH group schemes.
    # Material early deterioration = >1 extra exact lead event missed across
    # 1/3/6 horizons relative to frozen GBT, OR any increased standby false
    # alarm anchor count at p=.10. No worse early event misses vs native.
    p=(scores['residual']<min(scores[k] for k in ('old_gbt','native_like','clock_weather'))
       and e['residual']['missed_distinct_exact_lead_events']<=e['old_gbt']['missed_distinct_exact_lead_events']+1
       and e['residual']['missed_distinct_exact_lead_events']<=e['native_like']['missed_distinct_exact_lead_events']
       and e['residual']['false_positive_anchors']<=e['old_gbt']['false_positive_anchors'])
    return dict(standby_mean_macro_brier=scores,early_counts=e,pass_gate=bool(p))

def evaluate(a,lock,old,diag):
    es=[dataset_case(a.data_root,lock,q,include_aux=False) for q in IDS]
    assert set(e['id'] for e in es)==set(IDS);blocks={tuple(x['held_ids']):x for x in diag['blocked_folds']}
    blocked={k:[] for k in ('residual','old_gbt','native_like','clock_weather')};leave={k:[] for k in blocked};fold_support=[]
    for fold in BLOCKED_FOLDS:
        tr=[e for e in es if e['id'] not in fold];te=[e for e in es if e['id'] in fold]
        m=fit(tr);old_fold=blocks[fold]['models']
        # Existing immutable original blocked model weights; no new baseline fit.
        for e in te:
            v=predict(e['F'],e['native_cdf'],m,e['standby']);blocked['residual'].append(only_standby_metrics(e,v))
            blocked['old_gbt'].append(only_standby_metrics(e,cdf(e['F'],old_fold['main_tree'])))
            blocked['clock_weather'].append(only_standby_metrics(e,cdf(e['F'],old_fold['clock_weather'])))
            blocked['native_like'].append(only_standby_metrics(e,e['native_cdf']))
        fold_support.append(dict(role='blocked',held_ids=list(fold),fit_support=m['fit_support']))
    # Old leave-climate clock metrics already recorded on this exact frozen
    # standby cohort. Reuse those metrics unchanged; no clock model refit.
    old_clock={q['id']:q for q in diag['leave_climate_rows']['clock_weather']}
    for j,climate in enumerate(CI):
        tr=[e for e in es if e['climate']!=climate];te=[e for e in es if e['climate']==climate]
        m=fit(tr)
        for e in te:
            v=predict(e['F'],e['native_cdf'],m,e['standby']);leave['residual'].append(only_standby_metrics(e,v))
            leave['old_gbt'].append(only_standby_metrics(e,cdf(e['F'],old['leave_climate_models'][j])))
            leave['native_like'].append(only_standby_metrics(e,e['native_cdf']))
            leave['clock_weather'].append(old_clock[e['id']])
        fold_support.append(dict(role='leave_climate',held_climate=climate,held_ids=[e['id'] for e in te],fit_support=m['fit_support']))
    final=fit(es);bg=gate_table(blocked);lg=gate_table(leave)
    final.update(prereg_lock_sha256=sha(a.experiment_lock),source_fit_model_sha256=OLD_MODEL_SHA,fit_data_lock_sha256=PRIOR_FIT_LOCK,
                 qualified_for_control=False,FIT_gate_pass=bool(bg['pass_gate'] and lg['pass_gate']),old_CAL_opened=False,DEN_opened=False)
    write_json(a.out/'fit_model_uncalibrated.json',final)
    write_json(a.out/'fit_diagnostics.json',dict(scope='FIT-only standby landmark native residual comparison; no ATL CAL/DEN evaluation, no heat or utility model. Strict gate set before any new model fit.',
        blocked_gate=bg,leave_climate_gate=lg,FIT_gate_pass=final['FIT_gate_pass'],blocked_rows=blocked,leave_climate_rows=leave,blocked_macro={k:macro(v) for k,v in blocked.items()},leave_climate_macro={k:macro(v) for k,v in leave.items()},fold_support=fold_support,final_support=final['fit_support']))
    print('model SHA',sha(a.out/'fit_model_uncalibrated.json'),'diagnostics SHA',sha(a.out/'fit_diagnostics.json'))
    print(json.dumps(dict(blocked=bg,leave_climate=lg,pass_gate=final['FIT_gate_pass']),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--collection-lock',type=Path,required=True);p.add_argument('--prior-fit-lock',type=Path,required=True);p.add_argument('--old-model',type=Path,required=True);p.add_argument('--old-fit-diagnostics',type=Path,required=True);p.add_argument('--experiment-lock',type=Path,required=True);p.add_argument('--approved-lock-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--root-approved-fit',action='store_true',required=True);a=p.parse_args()
 assert sha(a.experiment_lock)==a.approved_lock_sha and sha(a.old_model)==OLD_MODEL_SHA and sha(a.old_fit_diagnostics)==OLD_DIAG_SHA and sha(a.prior_fit_lock)==PRIOR_FIT_LOCK
 lock=load_json(a.collection_lock);exp=load_json(a.experiment_lock);f=load_json(a.prior_fit_lock);old=load_json(a.old_model);diag=load_json(a.old_fit_diagnostics)
 assert sha(a.collection_lock)==f['collection_lock_sha256']==exp['collection_lock_sha256'] and exp['original_fit_lock_sha256']==PRIOR_FIT_LOCK and tuple(exp['fit_ids'])==IDS
 assert old['selected_family']=='main_tree' and not old['calibration_accessed'] and not old['independent_accessed']
 here=Path(__file__).resolve().parent
 for k,h in exp['sources'].items():assert sha(here/k)==h,k
 for i in IDS:
    d=a.data_root/'episodes'/i;pin=f['data_pins'][i];assert sha(d/'receipt.json')==pin['receipt_sha256'] and sha(d/'data.npz')==pin['data_sha256']
 assert not a.out.exists();a.out.mkdir();evaluate(a,lock,old,diag)
