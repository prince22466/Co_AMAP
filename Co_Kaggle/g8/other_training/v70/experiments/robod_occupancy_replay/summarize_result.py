"""Summarize already-frozen aggregate JSON (never reads replay arrays)."""
import argparse,gzip,json,hashlib
from pathlib import Path

def read(p):
 b=Path(p).read_bytes();return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)
def div(n,d):return n/d if d else None
def sum_admission(xs):
 k=('actual_vacant','actual_occupied','called_vacant','true_vacant_admitted','false_vacant_occupied','abstained');s={k:sum(r[k] for r in xs) for k in k};s.update(precision=div(s['true_vacant_admitted'],s['called_vacant']),recall=div(s['true_vacant_admitted'],s['actual_vacant']),false_vacancy_rate=div(s['false_vacant_occupied'],s['actual_occupied']));return s

def summarize(j):
 out={'scope':'Derived solely from exact aggregate report, no new model evaluation or raw trace access; each arm separately','source_evaluator_sha256':j['evaluator_sha256'],'source_release_sha256':j['release_sha256'],'arms':{}}
 for arm,a in j['per_arm'].items():
  rows=[r for r in j['rows'] if r['arm']==arm];o={'groups':a['groups'],'decisions':a['decisions'],'room_ticks':a['room_ticks'],'native':a['native'],'native_service_room_ticks':sum(r['scopes']['native_service'] for r in rows),'native_departure_gate_room_ticks':sum(r['scopes']['native_departure_gate'] for r in rows),'families':{},'hazard_primary_and_secondary':a['hazard'],'group_service_native_vs_prior':[]}
  for v,d in a['count_models'].items():
   o['families'][v]={}
   for b,r in d.items():
    xx=[y['models'][v][b] for y in rows];m={'conditioning':r['conditioning_totals'],'all_raw':r['all'],'positive_aggregate':r['positive_aggregate'],'native_service':r['native_service'],'native_departure_gate':r['native_departure_gate'],'frozen_thresholds':xx[0]['fixed_thresholds'],'raw_support_counts':{k:sum(y['scoped_count_metrics']['all']['now'][k] for y in xx) for k in ('raw_valid_room_ticks','raw_label_outside_model_support','raw_count_gt_K','raw_noninteger_count','raw_gt_K_despite_aggregate_support')},'standalone_and_rank':{}}
    for scope in ('all','positive_aggregate','native_service','native_departure_gate'):
     z=[y['model_only_admission'][scope] for y in xx];o2={k:sum_admission([q[k] for q in z]) for k in ('model_only_at_frozen_threshold','model_only_at_frozen_coverage_cutoff')};o2['unsupported_abstained_room_ticks']=sum(q['unsupported_abstained_room_ticks'] for q in z);rr=[q['retrospective_equal_native_call_budget'] for q in z];o2['retrospective_equal_native_call_budget']={'requested_calls':sum(q['requested_calls'] for q in rr),'available_groups':sum(q['available'] for q in rr),'true':sum(q.get('true_vacant_admitted',0) for q in rr),'false':sum(q.get('false_vacant_occupied',0) for q in rr),'note':'rank-only; unavailable if zero native calls or insufficient supported scores'};m['standalone_and_rank'][scope]=o2
    o['families'][v][b]=m
  hp=[r['hazard']['H1']['proper_hazard_metrics']['native_service'] for r in rows];n=sum(r['scored_native_proposals'] for r in hp);o['hazard_conditional_proper_native_service']={'scored':n,'actual_false':sum(r['actual_false_native'] for r in hp),'Brier':div(sum(r['conditional_false_Brier_sum'] for r in hp),n),'NLL':div(sum(r['conditional_false_NLL_sum'] for r in hp),n)}
  o['hazard_retrospective_matched_native_service']={}
  for k in ('0.9','0.7','0.5'):
   x=[r['hazard']['H1']['native_veto_at_frozen_cutoffs']['native_service'][k]['retrospective_matched_native_retention'] for r in rows];o['hazard_retrospective_matched_native_service'][k]={'available_groups':sum(r['available'] for r in x),'budget':sum(r['requested_calls'] for r in x),'true':sum(r.get('true_vacant_admitted',0) for r in x),'false':sum(r.get('false_vacant_occupied',0) for r in x),'false_runs':sum(r.get('false_runs',0) for r in x),'longest_false_run_ticks':max(r.get('longest_false_run_ticks',0) for r in x)}
  for r in rows:
   n=r['native']['native_service']['count_action'];ae=r['models']['augmented']['x']['native_veto']['native_service']['retained_applied_proposals'];ee=r['models']['expanded']['event']['native_veto']['native_service']['retained_applied_proposals'];h=r['hazard']['H1']['native_veto_at_frozen_cutoffs']['native_service']['0.9']['retained_applied_proposals'];o['group_service_native_vs_prior'].append({'group_id':r['group_id'],'native':{'true':n['true_vacant_admitted'],'false':n['false_vacant_occupied']},'prior_selected_augmented_x':{'true':ae['true_vacant_admitted'],'false':ae['false_vacant_occupied']},'expanded_event_descriptive_only':{'true':ee['true_vacant_admitted'],'false':ee['false_vacant_occupied']},'H1_H2_alias_primary':{'true':h['true_vacant_admitted'],'false':h['false_vacant_occupied']}})
  out['arms'][arm]=o
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('aggregate',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists();a.out.write_text(json.dumps(summarize(read(a.aggregate)),indent=2,allow_nan=False)+'\n')
