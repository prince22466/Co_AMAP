"""Reconcile four exact Denver diagnostic trajectory receipts, no controller changes."""
import argparse,hashlib,json
from pathlib import Path
KEYS=('energy','carbon','comfort')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__)
 for name in ('v68','v70','guard','learned'):a.add_argument('--'+name,type=Path,required=True)
 a.add_argument('--out',type=Path,required=True);a.add_argument('--provenance-dir',type=Path);x=a.parse_args()
 paths={k:getattr(x,k) for k in ('v68','v70','guard','learned')}
 rt={k:[json.loads(i) for i in (v/'rows.jsonl').open()] for k,v in paths.items()};base=rt['v68'];assert len(base)==1160
 for k,rr in rt.items():
    assert len(rr)==1160 and all(z['occ_hash']==b['occ_hash'] and z['end']==b['end'] for z,b in zip(rr,base))
 def metrics(r):
    v={k:sum(z['parts'][k] for z in r)/len(r) for k in KEYS}
    v.update(loss=sum(v.values()),cold=sum(z['cold'] for z in r),hot=sum(z['hot'] for z in r),occupied=sum(z['occupied'] for z in r),
             worst_cold_K=max(z['extreme_K'][0] for z in r),worst_hot_K=max(z['extreme_K'][1] for z in r))
    return v
 m={k:metrics(r) for k,r in rt.items()}
 for k,v in paths.items():
    r=json.load((v/'receipt.json').open());m[k]['meters']=r['raw_meter'];m[k]['terminal_tank_K']=rt[k][-1]['tank_after_K'];m[k]['room70_peak_hot_K']=max(max(0.,z['actual_room']['room_70']['K']-z['actual_room']['room_70']['hi']) for z in rt[k] if z['actual_room']['room_70']['n']>0)
    m[k]['room70_at_peak_stamp']=rt[k][1011]['actual_room']['room_70']['K']
 r=rt['learned'];verification=[z['vacancy_actual_evaluation'] for z in r if 'vacancy_actual_evaluation' in z];assert len(verification)==1160
 v={k:sum(z[k] for z in verification) for k in ('native_proposals','applied_vacancies','native_false_occupied','applied_false_occupied','native_true_vacancies','applied_true_vacancies','actual_false_retracted','actual_true_vacancy_retracted')}
 def runs(k):
    prev=set();active={};long=starts=0
    for z in verification:
        rooms=set(z[k]);starts+=len(rooms-prev);active={room:active.get(room,0)+1 for room in rooms};long=max([long]+list(active.values()));prev=rooms
    return {'distinct_runs':starts,'longest_ticks':long}
 v['native_proposal_false_runs']=runs('native_bad_rooms');v['applied_false_runs']=runs('applied_bad_rooms')
 v.update(supported_steps=r[-1]['model_supported_steps'],unsupported_steps=r[-1]['model_unsupported_steps'],veto_calls=r[-1]['guard_calls'],veto_rooms=r[-1]['guard_room_actions'])
 for k in paths:
    if k!='learned':v['action_changes_vs_'+k]=sum(a['action_digest']!=b['action_digest'] for a,b in zip(r,rt[k]))
 opened={k:metrics(z[1151:]) for k,z in rt.items()}
 mapping=json.load((paths['learned']/'mapping.json').open());fields=mapping['cfields']
 sel=[i for i,k in enumerate(fields) if ('VAV_70_' in k and ('damper' in k or 'valve' in k)) or ('ahu_8_' in k and ('supply_air_temperature' in k or 'static_pressure' in k or 'recirculation' in k))]
 proof=[]
 for t in (990,1000,1011):
    z=r[t];proof.append({'t':t,'end':z['end'],'actual_K':z['actual_room']['room_70']['K'],'actual_occupancy':z['actual_room']['room_70']['n'],'target_verifier':z['targets']['room_70']['verifier'],
     'normalized_commands':{case:{fields[i]:rt[case][t]['cmd_continuous'][i] for i in sel} for case in paths}})
 out={'scope':'previously exposed Denver5 exact diagnostic prefix; frozen occupancy model not selected on test','steps':1160,'all_actual_per_room_occupancy_hashes_match':True,'metrics':m,'next_opening_nine_ticks':opened,'same_trajectory_proposal_vs_applied_verification':v,'room70_applied_target_and_action_proof':proof}
 if x.provenance_dir:
    p=x.provenance_dir;out['source_hashes']={'build_receipt':sha(p/'denver-build-receipt.json'),'candidate_receipt':sha(paths['learned']/'receipt.json'),'runner':sha(p/'replay_model_denver.py'),'frozen_model':sha(p/'final-augmented/model.json'),'reviewed_freeze':sha(p/'all-models-freeze-reviewed.json'),'frozen_test':sha(p/'frozen-test.json')}
 x.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
