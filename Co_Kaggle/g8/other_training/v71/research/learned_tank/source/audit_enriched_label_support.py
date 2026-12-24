"""Approved FIT-only causal feature/label and scalar proxy support audit.
No learner fit, no CAL or heldout path, no new simulation.
"""
from pathlib import Path
import argparse,hashlib,json
from tank_enriched_dataset import IDS,DELTAS_K,ENRICHED_FEATURE_NAMES,dataset_case,support_summary
from verify_enriched_fit import LOCK_SHA,sha
ALL_VERIFIED='9d4ede18f0f746e7f11c85ab1c51c42de9939b028c99d5238e9e98afc1ffe894'
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--collection-lock',type=Path,required=True);p.add_argument('--verification',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert sha(a.collection_lock)==LOCK_SHA and sha(a.verification)==ALL_VERIFIED
 lock=json.loads(a.collection_lock.read_text());verified=json.loads(a.verification.read_text())
 assert tuple(lock['fit_ids'])==IDS and tuple(v['id'] for v in verified['cases'])==IDS
 rows=[]
 for ident in IDS:
    e=dataset_case(a.root,lock,ident);v=support_summary(e);rows.append(v)
    print(ident,'starts',v['native_idle_to_active_starts'],'spaced30',v['native_30min_separated_starts'],'spaced60',v['native_60min_separated_starts'],'censor',v['censored_anchors'],'precharge',v['precharge_summary']['distinct_future_target_rises'],'aux spells/complete/useful',v['aux_spells'],v['aux_complete_spells'],v['aux_useful_spells'],flush=True)
 totals={k:sum(r[k] for r in rows) for k in ('steps','valid_features','native_active_ticks','actual_active_ticks','native_idle_to_active_starts','native_30min_separated_starts','native_60min_separated_starts','idle_anchors','standby_anchors','observed_next_event_anchors','censored_anchors','actual_delivered_positive_heat_kwh','aux_eligible_anchors','aux_spells','aux_complete_spells','aux_useful_spells')}
 aux={}
 for delta in DELTAS_K:
    qs=[v['aux_by_delta'][str(delta)] for v in rows];keys=('labelled_anchors','distinct_spells','coalesced_anchors','coalesced_spells','censored_anchors','useful_completed_anchors','useful_completed_spells')
    aux[str(delta)]={k:sum(q[k] for q in qs) for k in keys}
    aux[str(delta)].update(groups_with_aux=sum(q['distinct_spells']>0 for q in qs),groups_with_complete=sum(q['coalesced_spells']>0 for q in qs),groups_with_useful=sum(q['useful_completed_spells']>0 for q in qs),maximum_observed_active_gap_steps=max(q['maximum_observed_active_gap_steps'] for q in qs),censor_reasons={k:sum(q['censor_reasons'].get(k,0) for q in qs) for k in sorted({k for q in qs for k in q['censor_reasons']})})
 pre=dict(groups_with_rises=sum(r['precharge_summary']['distinct_future_target_rises']>0 for r in rows),distinct_future_target_rises=sum(r['precharge_summary']['distinct_future_target_rises'] for r in rows),distinct_rises_with_observed_next_flow=sum(r['precharge_summary']['distinct_rises_with_observed_next_flow'] for r in rows))
 here=Path(__file__).resolve().parent
 x=dict(scope='FIT-only exact supplemental causal label support audit. Flow starts overlap within weather/building/day; separation metrics are operational counts, not statistical independence. Auxiliary repeated anchors and candidate delta grid not additional independent spells. Actual positive physically delivered reheat kWh is observed factual label, fixed-native scalar inventory reuse remains counterfactual proxy. CAL/independent roles unopened.',collection_lock_sha256=LOCK_SHA,all_fit_verification_sha256=ALL_VERIFIED,source_hashes={k:sha(here/k) for k in ('tank_features.py','tank_enriched_features.py','tank_enriched_dataset.py','verify_enriched_fit.py','audit_enriched_label_support.py')},feature_names=list(ENRICHED_FEATURE_NAMES),case_support=rows,totals=totals,precharge_summary=pre,auxiliary_by_delta=aux)
 assert not a.out.exists();a.out.write_text(json.dumps(x,indent=2));print(json.dumps(dict(totals=totals,precharge=pre,aux=aux),indent=2));print('support SHA',sha(a.out))
