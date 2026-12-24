"""Fresh ATL CAL exact case/label availability audit and source/data lock,
after all registered physical receipts verified. No model predictions or
calibrator fit, no independent DEN view/labels.
"""
from pathlib import Path
import argparse,json,hashlib
from tank_cal_dataset import IDS,dataset_case,support_summary
from verify_enriched_cal import LOCK_SHA,sha
MODEL='4193cba2fefc7961017c26ce27ed3ca676ab41d5fe55cf9b32cbd6e84ab209d8'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--collection-lock',type=Path,required=True);p.add_argument('--verification',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert sha(a.collection_lock)==LOCK_SHA and sha(a.model)==MODEL
 lock=json.loads(a.collection_lock.read_text());v=json.loads(a.verification.read_text());assert tuple(lock['cal_ids'])==IDS and tuple(q['id'] for q in v['cases'])==IDS
 assert v['lock_sha256']==LOCK_SHA and lock['frozen_primary_model_sha256']==MODEL
 art=json.loads(a.model.read_text());assert art['predictor_FIT_gate']['predictor_FIT_gate'] and not art['calibration_accessed'] and not art['independent_accessed']
 rows=[];pins={}
 for q in v['cases']:
    ident=q['id'];d=a.root/'episodes'/ident;assert sha(d/'receipt.json')==q['receipt_sha256'] and sha(d/'data.npz')==q['data_sha256']
    pins[ident]=dict(receipt_sha256=q['receipt_sha256'],data_sha256=q['data_sha256'])
    e=dataset_case(a.root,lock,ident,include_aux=False);s=support_summary(e)
    # Scope: primary event timing only. No heat/utility qualification or
    # scalar proxy labels in this CAL audit. Physical meter checks already
    # independent verified; no prediction or model fitting.
    s={k:s[k] for k in ('id','climate','weather_strip','steps','valid_features','native_active_ticks','actual_active_ticks','native_idle_to_active_starts','native_30min_separated_starts','native_60min_separated_starts','idle_anchors','standby_anchors','observed_next_event_anchors','censored_anchors','horizons')}
    rows.append(s);print(ident,s['native_idle_to_active_starts'],s['native_30min_separated_starts'],s['censored_anchors'])
 totals={k:sum(r[k] for r in rows) for k in ('steps','valid_features','native_active_ticks','actual_active_ticks','native_idle_to_active_starts','native_30min_separated_starts','native_60min_separated_starts','idle_anchors','standby_anchors','observed_next_event_anchors','censored_anchors')}
 audit=dict(scope='Fresh ATL CAL label-support audit only, no forecast predictions or model calibration. All roles disjoint, fixed group metadata, no independent DEN access.',cases=rows,totals=totals,groups_with_separated_starts=sum(r['native_30min_separated_starts']>0 for r in rows))
 assert not a.out.exists();a.out.mkdir()
 support=a.out/'cal_label_support.json';support.write_text(json.dumps(audit,indent=2))
 here=Path(__file__).resolve().parent
 files=('spec.py','features_physical.py','tank_features.py','tank_dataset.py','tank_survival.py','train_tank_survival.py','tank_physical_capture.py','collect_enriched_tank_cal.py','verify_enriched_cal.py','tank_enriched_features.py','tank_cal_dataset.py','tank_enriched_survival.py','calibrate_enriched_survival.py','prepare_calibration_data_lock.py')
 d=dict(scope='Fresh ATL one-time primary conditional hazard calibration only; frozen FIT GBT model weights and family unchanged, no heat/utility calibration, no independent DEN access. Exact data/source pins.',collection_lock_sha256=LOCK_SHA,all_cal_verification_sha256=sha(a.verification),cal_label_support_sha256=sha(support),frozen_model_sha256=MODEL,cal_ids=list(IDS),data_pins=pins,sources={k:sha(here/k) for k in files},protocol='One shared positive-slope affine conditional interval-logit calibrator: positive slope in [0,5], intercept [-20,20], identity-centered ridge .001, L-BFGS-B group-balanced likelihood, no tuning or repeat. CDF monotonic by cumulative product, report raw/calibrated and baselines, reliability bins, early exact-lead miss/false alarm, group mean bias sensitivity (not confidence), restricted timing error. No control qualification.')
 f=a.out/'calibration_data_lock.json';f.write_text(json.dumps(d,indent=2));print('CAL audit SHA',sha(support));print('CAL lock SHA',sha(f));print(json.dumps(totals,indent=2))
if __name__=='__main__':main()
