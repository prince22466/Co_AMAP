"""Finite indexed archive audit only: SHA/capacity provenance, no coordinates, fits or metric calls."""
import json,gzip,sys,hashlib
from pathlib import Path
from decimal import Decimal as D,getcontext
from collections import Counter,defaultdict
getcontext().prec=90
P='research_astra_solver/'
DOCS={
'polish/README.md':'200 cluster refits across 8 incumbent groups; no shorter hard LP. Overlap residual is not endpoint width.',
'polish/adjacent.md':'88 starts, 264 stages; no exact improvement. Stages are not independently evaluated moves with matched direct and physical endpoints.',
'polish/bearing_modes.md':'One incumbent per size; no exact win over baseline. No pool of five separate winning parents.',
'method/README.md':'24 matched pairs; two arms, no shorter hard LP or three-parser offer.',
'faces/README.md':'108 finite models; all reported infeasible. Not real endpoint rankings.',
P+'recover29/README.md':'Two optimizer objectives per common complete seed; continuation varies moves starting from only two first-pass finalists. All one n28-donor lineage.',
P+'post29/README.md':'One n28 donor lineage, reference-informed; gate cannot be validated out of lineage. Numerical center LPs are not exact labels.',
P+'rowphase29/README.md':'521 paired row selections, two methods per specification. Same n28 donor lineage. Geometry informed by n29 diagnosis.',
P+'exchange29/README.md':'135 paired action specs from ONE generated n28-lineage parent. Both choices informed by the post-hoc reference schedule; not clean holdout. Direct ablation and promoted finalists have different expensive-polish selection policies.',
P+'recover55/README.md':'259 shared initial states; only direct/exchange. Numeric LP vs selected exact endpoint distinctions audited separately below.',
P+'junction274/README.md':'8 pairs/16 accepted complete layouts; only two arms. Four nearly symmetry-related sectors are not independent source lineages.',
P+'orderdag/README.md':'32 cold cases per count, three matched decoder arms, not four prefit geometry moves available for selection.',
P+'setdenoise/README.md':'24 cold starts per held-out count; three arms; near-legal noising diagnostic does not establish cold discovery.',
P+'replicas/README.md':'Matched races have at most three algorithms at a fixed budget; different race durations/schedules and counts not independent moves on a matched start.',
P+'saddles/README.md':'Multiple kicks around one starting physical basin per count, not five independent parents per lineage.',
P+'orbits/README.md':'Two arms, four shared starts from same n377 source; successive stages not alternative actions.',
P+'shape303/README.md':'Excursion vs square-only arms from n303 source plus registered variants; do not identify per-tape control as unrelated starting donor.',
P+'corner456/README.md':'Two arms and eight tapes; only selected starts receive extra true-square final polish.',
P+'coupled/README.md':'One actual n338 source; guided/shuffled rotations, not five independent winning parent geometries.',
P+'lifting/README.md':'24 matched n11 calibration seeds; two arms.',
'research_astra_construction/sizeswap/sealed/README.md':'Three matched methods per cold n11/n18 start, 72 verified endpoints; three not four.',
'research_astra_construction/gram/sealed/README.md':'Two rank paths per cold n11/n18 start; different protocols not joined across files.'}
def pull(status):
 if not status:return ['no_retained_three_route_label',None]
 if set(status)!={'decimal','round_trip','default'}:return ['incomplete_routes',None]
 if any(x.get('reason')!='ok' or x.get('side') is None for x in status.values()):return ['rejected_or_mixed_routes',None]
 return ['verified',str(max(D(x['side']) for x in status.values()))]
def extract(root):
 H={}
 def get(s):
  b=(root/s).read_bytes();H[s]=hashlib.sha256(b).hexdigest();return gzip.decompress(b) if s.endswith('.gz') else b
 def d(s):return json.loads(get(s))
 for p in DOCS:get(p)
 hist={}
 for src in ['easy_calibration','calibration_final_s3','calibration_final_s5']:
  r=d('method/'+src+'.json')['runs'];v=[]
  for z in r:
   st,L=pull(z.get('v20'))
   if st=='no_retained_three_route_label' and z.get('lp_side') is None:st='no_hard_lp_endpoint'
   v.append([z['n'],z['method'],z['start'],st,L])
  hist[src]=v
 fault=[]
 for k,z in enumerate(d(P+'fault/runs.json.gz')):
  for t in z['trials']:
   assert t['metric_status']=='three_route_ok'
   fault.append([k,t['slip'],t['measured_side']])
 chain=[]
 for t in d(P+'chain/walks.json'):
  parent='SOURCE'
  for r in t['trace']:
   assert r['status']=='legal' and set(r['three_route_sides'])=={'decimal','round_trip','default'}
   L=str(max(D(v) for v in r['three_route_sides'].values()))
   aid=hashlib.sha256(json.dumps(r['proposal'],separators=(',',':')).encode()).hexdigest()[:16]
   chain.append([parent,aid,L,t['base']]);parent=r['sha256'] if r['accepted'] else parent
 cases={}
 for name in ('recover55','exchange29'):
  A=[]
  for a in range(2):
   rr=d(P+name+'/rows_'+str(a)+'.json.gz')
   A.append([[r['i'],r.get('v') is not None,pull(r.get('v20')),pull(r.get('polished_v20'))] for r in rr])
  cases[name]=A
 zz=d(P+'exchange29/checks.json')
 cal={'direct':pull(zz['simple_unmodified_start']['v20']),'before_dilation':pull(zz['simple_unmodified_start']['before_guard_v20']),'selected_parents_primary':[str(y['best_primary'])for y in zz['arms']],
      'selected_best_descendant':[pull(y['v20']) for y in zz['arms']]}
 return {'canonical_input_sha256':H,'documentation_screen':DOCS,'historical':hist,'n51':fault,'n132':chain,'per_stage':cases,'n29_posthoc':cal}
def report(x):
 H={}
 for name,r in x['historical'].items():
  dd=defaultdict(list)
  for n,m,k,s,L in r:
   if L is not None:dd[n].append((m,D(L)))
  panels=[]
  for n,mv in sorted(dd.items()):
   # Fixed and snap omit the three nonlinear stages; exclude from EQUAL-BUDGET comparison.
   b=[l for m,l in mv if m=='direct'];valid=[l for m,l in mv if m in ('direct','jitter')];alt=[l for m,l in mv if m=='jitter']
   z={'n_provenance_only':n,'accepted_arms_all_budgets':len(mv),'accepted_equal_budget_actions_including_direct':len(valid),'direct_width':str(b[0]) if b else None,
      'best_equal_budget_width':str(min(valid)) if valid else None,'equal_budget_oracle_drop':str(b[0]-min(valid)) if b else None,
      'positive':bool(b and len(valid)>=4 and b[0]-min(valid)>=D('.001'))}
   panels.append(z)
  H[name]={'nominal_attempts':len(r),'label_status':dict(Counter(z[3] for z in r)),'source_cases':len(panels),
           'groups_4_equal_budget_and_verified_direct':sum(a['direct_width'] is not None and a['accepted_equal_budget_actions_including_direct']>=4 for a in panels),
           'positive_parent_count':sum(z['positive'] for z in panels),'per_parent':panels}
 f=defaultdict(dict)
 for p,a,l in x['n51']:f[p][str(a)]=D(l)
 fd=[v['0.0']-min(v.values())for v in f.values()]
 graph=defaultdict(dict);bas=D(x['n132'][0][3])
 for p,a,l,_ in x['n132']:graph[p].setdefault(a,[]).append(D(l))
 # Count by exact archive parent identity only; collapsing near clones can only reduce the number.
 g=Counter(len(m) for m in graph.values())
 paired={}
 for name,arms in x['per_stage'].items():
  counts={};union=[]
  for s,key in [(2,'accepted_initial_hard_fit'),(3,'accepted_selected_polish')]:
   v=[{i[0]:D(i[s][1])for i in r if i[s][1] is not None} for r in arms];intersection=v[0].keys() & v[1].keys()
   counts[key]=dict(accepted_per_arm=[len(t)for t in v],not_retained_or_rejected_by_arm=[dict(Counter(i[s][0]for i in r))for r in arms],
                    fully_labelled_pair_ids=len(intersection),arm_1_beats_0_by_minimum=sum(v[0][i]-v[1][i]>=D('.001') for i in intersection))
  counts['distinct_ids_with_any_retained_valid_stage_per_arm']=[sum(i[2][1] is not None or i[3][1] is not None for i in r)for r in arms]
  counts['attempted_per_arm']=[len(r)for r in arms];counts['numeric_lp_completed_per_arm']=[sum(i[1] for i in r)for r in arms]
  counts['meaning']='n55: arm0 direct, arm1 exchange; n29: arm0 target-informed exchange and arm1 matched decoy, not a direct-vs-move baseline. Raw and polished same-ID results are stages, not additional actions.'
  paired[name]=counts
 pos=sum(q['positive_parent_count'] for q in H.values());assert pos==1 and max(fd)<D('.001') and sum(v for n,v in g.items()if n>=4)==1
 c=x['n29_posthoc'];delta=D(c['direct'][1])-min(D(DP[1]) for DP in c['selected_best_descendant'])
 return {'scope':'bounded canonical historical-calibration, fault, chain, n29/n55 result receipts and explicitly indexed method documentation; not a claim about every possible archive',
    'preregistered_gate':{'accepted_moves_per_parent_min':4,'independent_source_lineages_min':3,'distinct_heldout_lineages_min':2,'oracle_positive_distinct_parents_per_each_holdout_min':5,'minimum_direct_minus_oracle_width':'.001'},
    'labels':'three already-recorded accepted pinned endpoints; worst of literal/round-trip/default widths, exact Decimal arithmetic. Fault uses its labelled prior three-route maximum. No rescoring.',
    'historical_calibration':H,'n51':{'source_lineages':1,'nominal_cut_contexts':len(f),'trial_moves_per_context':sorted(set(map(len,f.values()))),'fully_three_route_paths':sum(map(len,f.values())),'positive_even_before_symmetry_dedup':sum(v>=D('.001') for v in fd),'max_oracle_drop':str(max(fd))},
    'n132':{'visits':len(x['n132']),'physical_parent_provenances_before_near_clone_dedup':len(graph),'unique_outgoing_action_degrees_and_parents':dict(sorted(g.items())),'parents_with_degree_at_least_four':[p for p,v in graph.items() if len(v)>=4],'best_width_offered_from_source':str(min(y for a in graph['SOURCE'].values() for y in a)),'archived_unchanged_source_width':str(bas),'matched_direct_refit_per_intermediate_parent':False,'warning':'Recovery from the top of an uphill path is not a same-parent direct control.'},
    'two_arm_stages':paired,'posthoc_n29':{'same_parent_count':1,'direct_status_before_transport_guard':c['before_dilation'][0],'accepted_direct_ablated_width':c['direct'][1],'difference_to_best_full_descendant':str(delta),'clean_holdout':False,'note':'Final descendant includes later contraction, may have more compute than direct; not used for eligibility. All trials descend from one parent; target adjacency informed scheduling.'},
    'other_indexed_protocols':x['documentation_screen'],'decision':{'qualifying_heldout_lineages_demonstrated':0,'opportunity_gate_passed':False,'ranker_trained':False,'new_fits':0,'new_scorer_calls':0,'postfit_features_used':0,'note':'Many distinct source lineages exist; none of the indexed cohorts establishes five independent opportunity-bearing, fully labelled parents at four comparable actions. No assumption missing endpoints are failures.'},
    'canonical_inputs_hashed':len(x['canonical_input_sha256'])}
if __name__=='__main__':
 if sys.argv[1]=='extract':
  x=extract(Path(sys.argv[2]));b=json.dumps(x,sort_keys=True,separators=(',',':')).encode()
  Path(sys.argv[3]).write_bytes(gzip.compress(b,mtime=0))
 elif sys.argv[1]=='audit':
  x=json.loads(gzip.decompress(Path(sys.argv[2]).read_bytes()))
  print(json.dumps(report(x),indent=2))
 else:raise SystemExit('extract <g9-temp8 dir> <stripped.json.gz> | audit <stripped.json.gz>')
