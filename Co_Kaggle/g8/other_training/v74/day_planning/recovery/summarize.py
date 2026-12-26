"""Aggregate only; base-path defaults refer to frozen known-FIT dev archives, not public case-level raw labels."""
import sys,json,hashlib,os
from pathlib import Path
import numpy as np
sys.path.insert(0,os.environ['RECOVERY_HARNESS'])
from compare import pair
D=Path(__file__).parent
TERMS=('loss','energy','carbon','comfort')
def J(p):return json.loads(Path(p).read_text())
def opening_snap(x):
 return {k:x['metrics']['opening_tail'][k] for k in ('degree_minutes','person_degree_minutes','worst_cold_K','worst_hot_K','over_2K','over_5K')}
def main():
 allout={};modes=('pre','post','both','shift','interval','glide','wait','pooled','pace')
 for md in modes:
  cases={}
  for p in sorted((D/md).glob('tr-count??.json')):
   c=p.stem;base=Path(os.environ['RECOVERY_BASE_RESULTS'])/p.name
   if not base.exists():base=Path(os.environ['RECOVERY_EXPANSION_RESULTS'])/p.name
   b=J(base);q=J(p);r=pair(base,p);abs0=r['material_tails']['absolute'];direct={k:v for k,v in q['planner_diagnostics'].items() if k.startswith('rx_')}
   case={k:r[k] for k in ('baseline','candidate','relative_pct','changed','tail_failures','no_added_faults','passes_joint','baseline_sha256','candidate_sha256','action_sha256','reward_sha256')};case.update(diag=direct,baseline_room_tail=b['metrics']['room_tail'],candidate_room_tail=q['metrics']['room_tail'],material={k:abs0[k] for k in ('maximum_increase_K','new_crossing_gt_2_K','new_crossing_gt_5_K','worsened_gt_0p5_K')},opening_baseline=opening_snap(b),opening_candidate=opening_snap(q),meters_before=b['meters'],meters_after=q['meters'])
   ref=Path(os.environ['RECOVERY_CENSUS_RESULTS'])/(c+'.aggregate.json');p2=p.with_suffix('.meters.json')
   if ref.exists() and p2.exists():
    comp={};cc=J(p2);bb=J(ref)['by_building_phase']
    for phase in ['preopen_65to180','preopen_le60','first60_occupied']:
     if phase not in cc or phase not in bb:continue
     comp[phase]={k:dict(baseline=bb[phase].get(k,0.),candidate=cc[phase].get(k,0.),delta=cc[phase].get(k,0.)-bb[phase].get(k,0.)) for k in ('kWh_gas','kWh_compressor','kWh_fan','kWh_pump','comfort','energy','carbon')}
    case['phase_costs']=comp
   cases[c]=case
  if not cases:continue
  def panel(cs):
   before={k:float(np.mean([x['baseline'][k] for x in cs])) for k in TERMS};after={k:float(np.mean([x['candidate'][k] for x in cs])) for k in TERMS}
   return dict(cases=len(cs),baseline=before,candidate=after,relative_pct={k:100.*(after[k]/before[k]-1.) for k in TERMS},actions_changed=sum(x['changed'] for x in cs),strict_tails_failed=sum(x['tail_failures'] for x in cs),accepted_cases=sum(x['passes_joint'] for x in cs),new_gt2=sum(x['material']['new_crossing_gt_2_K'] for x in cs),new_gt5=sum(x['material']['new_crossing_gt_5_K'] for x in cs), max_paired_increase_K=max(x['material']['maximum_increase_K'] for x in cs),opening_person_deg_min=sum(x['opening_candidate']['person_degree_minutes'] for x in cs),baseline_opening_person_deg_min=sum(x['opening_baseline']['person_degree_minutes'] for x in cs))
  four=[x for c,x in cases.items() if c in ['tr-count01','tr-count04','tr-count05','tr-count07']];allout[md]={'primary':panel(four) if four else {},'all':panel(list(cases.values())),'rows':cases}
 (D/'aggregate.json').write_text(json.dumps(allout,indent=2,sort_keys=True));return allout
if __name__=='__main__':
 for m,z in main().items():print(m,z['primary'])
