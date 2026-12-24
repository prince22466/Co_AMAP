"""One fixed FIT-only standby residual source/data preregistration and label support audit.
No ATL CAL or DEN access, no model predictions/fit, no heat retraining.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from tank_enriched_dataset import IDS,dataset_case
from standby_landmark_residual import H,spells,observed,NAMES,RIDGE_LAMBDA,MIN_EVT_TICKS,MIN_GROUPS
from tank_dataset import sha,load_json,write_json
PRIOR_LOCK='abe63ded80aabbfd43689c4a534a8b43ee6dc3b8535a08ece6d3015dc770cfe8'
OLD_MODEL='4193cba2fefc7961017c26ce27ed3ca676ab41d5fe55cf9b32cbd6e84ab209d8'
OLD_DIAG='0fb62073453aa7c3e09ba472d7388a658c3bb20873b8a66efa77255514a7d86c'
COLL='8fa23ac0a56f5818440594dee3b884a179f9ded157273e9876ae7e63958491f3'
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--collection-lock',type=Path,required=True);p.add_argument('--prior-fit-lock',type=Path,required=True);p.add_argument('--old-model',type=Path,required=True);p.add_argument('--old-fit-diagnostics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert sha(a.collection_lock)==COLL and sha(a.prior_fit_lock)==PRIOR_LOCK and sha(a.old_model)==OLD_MODEL and sha(a.old_fit_diagnostics)==OLD_DIAG
 coll=load_json(a.collection_lock);fit_lock=load_json(a.prior_fit_lock);rows=[]
 for i in IDS:
    d=a.data_root/'episodes'/i;pin=fit_lock['data_pins'][i];assert sha(d/'receipt.json')==pin['receipt_sha256'] and sha(d/'data.npz')==pin['data_sha256']
    e=dataset_case(a.data_root,coll,i,include_aux=False);m=e['standby'];sp=spells(m);z={}
    for h in H:
        q,y=observed(e,h);pos=q&y;z[str(h)]=dict(scored=int(q.sum()),positive_anchors=int(pos.sum()),distinct_positive_event_ticks=len(set(e['event_index'][pos].tolist())),spells_scored=len(set(sp[q].tolist())),spells_with_positive=len(set(sp[pos].tolist())),censored=int((m&~q).sum()))
    rows.append(dict(id=i,climate=e['climate'],weather_strip=e['weather_strip'],landmarks=int(m.sum()),contiguous_standby_spells=len(set(sp[m].tolist())),horizons=z))
 totals={}
 for h in H:
    q=[r['horizons'][str(h)] for r in rows];totals[str(h)]={k:sum(v[k] for v in q) for k in q[0]};totals[str(h)]['positive_groups']=sum(v['distinct_positive_event_ticks']>0 for v in q)
 assert not a.out.exists();a.out.mkdir()
 support=dict(scope='FIT-only public-empty/offschedule native-idle landmark support (not independent events; separate spell groups), no new fit or raw CAL/DEN access',cases=rows,horizon_totals=totals,landmarks=sum(r['landmarks'] for r in rows),contiguous_standby_spells=sum(r['contiguous_standby_spells'] for r in rows))
 sp=a.out/'standby_label_support.json';write_json(sp,support)
 here=Path(__file__).resolve().parent
 files=('tank_features.py','tank_enriched_features.py','tank_enriched_dataset.py','tank_dataset.py','tank_survival.py','train_tank_survival.py','tank_enriched_survival.py','train_enriched_survival.py','verify_enriched_fit.py','tank_physical_capture.py','standby_landmark_residual.py','train_standby_landmark.py','prepare_standby_landmark_lock.py','test_standby_landmark.py')
 lock=dict(scope='One fixed targeted FIT-only public-empty/offschedule native-idle landmark residual CDF experiment. No ATL CAL or DEN read, no simulation, heat/utility retrain, model promotion or cap expansion.',collection_lock_sha256=COLL,original_fit_lock_sha256=PRIOR_LOCK,original_fit_model_sha256=OLD_MODEL,original_fit_diagnostics_sha256=OLD_DIAG,fit_ids=list(IDS),fit_label_support_sha256=sha(sp),sources={k:sha(here/k) for k in files},feature_names=list(NAMES),ridge_lambda=RIDGE_LAMBDA,sparse_horizon_fallback=dict(min_distinct_positive_event_ticks=MIN_EVT_TICKS,min_positive_groups=MIN_GROUPS,unsupported='exact native CDF knot, preserve under bounded segment PAVA'),weighting='Each standby landmark is one causal decision; equal contiguous standby spell weight within each case; each case equal weight; horizon-specific observed event/complete non-event only, no censored partial negatives. No all-idle occupied/cycling rows. Ridge residual toward native zero correction, all weights/intercept penalized. No hyperparameter search.',gate='Both fixed blocked building/weather-strip and leave-climate FIT schemes: strict mean macro standby Brier improvement vs frozen GBT, native recurrence and clock/weather baseline; material early deterioration = >1 extra missed distinct exact 1/3/6 tick lead event summed vs frozen GBT at p=.10 OR any increase aggregate false-positive standby anchors vs GBT OR any increase missed distinct exact early events vs native. Same cohort and immutable comparator weights/metrics. If fails, stop no new CAL or independent. No heat/utility model.',PAVA='unsupported sparse native knots fixed exactly, learned segments clipped to adjacent prior knot bounds then equal-horizon isotonic projection.')
 q=a.out/'experiment_lock.json';write_json(q,lock)
 print('support SHA',sha(sp),'lock SHA',sha(q));print(json.dumps(dict(landmarks=support['landmarks'],spells=support['contiguous_standby_spells'],horizon_totals=totals),indent=2))
