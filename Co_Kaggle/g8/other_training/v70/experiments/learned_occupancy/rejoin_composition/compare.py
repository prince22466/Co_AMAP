"""Compare only the five predeclared, already-exposed Denver5 prefix arms."""
from pathlib import Path
import argparse,json,hashlib,math
from collections import defaultdict
K=('energy','carbon','comfort')
PINNED={'native68':'444cd94422c28eca42c41a60b121b5f7fd6025c2e12a768837ba2fc5eec0b606','orig70':'947aca81ec48c121585b46ec43b4515ebb54020b72bd4115d062d5382ac3a15f','learned_orig70':'011c6ac16d29f65762b6420a9a94856c2202f02e26dddb4480fa257755726bf7'}
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_rows(p,n=None):
    with p.open() as f:
        out=[]
        for i,z in enumerate(f):
            if n is not None and i>=n:break
            out.append(json.loads(z))
    return out

def metrics(rows):
    c={k:math.fsum(z['parts'][k] for z in rows)/len(rows) for k in K}
    c.update(loss=sum(c.values()),steps=len(rows),cold=sum(z['cold'] for z in rows),hot=sum(z['hot'] for z in rows),occupied_room_steps=sum(z['occupied'] for z in rows),worst_cold_K=max(z['extreme_K'][0] for z in rows),worst_hot_K=max(z['extreme_K'][1] for z in rows))
    return c

def pct(a,b):
    return 100*(b-a)/a if a!=0 else (0. if b==0 else None)

def roomtails(rows,truth):
    """Use exactly-matched all-room occupancy and comfort bounds. Historic logs retain temperatures only in their intentionally detailed window."""
    tails={}
    for z,b in zip(rows,truth):
        native_t=z['all_room_temps']; t=b['all_room_scored']; assert set(t)==set(native_t)
        for r,v in t.items():
            if v[1]<=0:continue
            if r in z['actual_room']:
                a=z['actual_room'][r];assert (a['n'],a['lo'],a['hi'],a['K'])==(v[1],v[2],v[3],native_t[r])
            c=max(0.,v[2]-native_t[r]);h=max(0.,native_t[r]-v[3]);q=tails.setdefault(r,[0,0,0.,0.]);q[0]+=int(c>0);q[1]+=int(h>0);q[2]=max(q[2],c);q[3]=max(q[3],h)
        # Cross-check the reconstructed detailed window against each old
        # aggregate actual tail row (guarantees occupied band alignment).
        active=[(max(0.,v[2]-native_t[r]),max(0.,native_t[r]-v[3])) for r,v in t.items() if v[1]>0]
        assert len(active)==z['occupied'] and sum(c>0 for c,h in active)==z['cold'] and sum(h>0 for c,h in active)==z['hot']
        assert max([c for c,h in active]+[0.])==z['extreme_K'][0] and max([h for c,h in active]+[0.])==z['extreme_K'][1]
    return tails

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('native68','orig70','learned_orig70','rejoin','combined','out'):a.add_argument('--'+n.replace('_','-'),type=Path,required=True)
    args=a.parse_args(); paths={n:getattr(args,n) for n in ('native68','orig70','learned_orig70','combined')}
    r={n:read_rows(p/'rows.jsonl') for n,p in paths.items()};b=r['native68'];assert len(b)==1160
    for n,p in paths.items():
        if n in PINNED:assert sha(p/'rows.jsonl')==PINNED[n]
        assert len(r[n])==1160 and all(z['step']==x['step'] and z['end']==x['end'] and z['occ_hash']==x['occ_hash'] for z,x in zip(r[n],b)),n
    jr=args.rejoin; rr=json.loads((jr/'receipt.json').read_text()); assert rr['notebook_sha']=='69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1' and rr['case']=='building_train_5/denver_3' and rr['steps']==8640 and rr['seed']==701613
    assert sha(jr/'trace.jsonl')=='b2056627dbd483db097de90a2dc7d9a5a5371b63970cbf1ce01a6d57c33495b4' and sha(jr/'actions.json')=='520a3bfdf02984a7ea53f51196af8eba3d00b99c09e404a1bf3bf0f034acfdc5' and sha(jr/'receipt.json')=='439bb15e8acbfd69ca0a62a2418f7b723e0000480e7b24b99fb0ed601394dad7'
    j=read_rows(jr/'trace.jsonl',1160); ah=json.loads((jr/'actions.json').read_text());assert len(j)==1160 and len(ah)==8640
    r['rejoin']=[dict(step=i,end=z['stamp'],parts=dict(zip(('comfort','energy','carbon'),z['weighted_parts'])),cold=int(z['rooms'][0]),hot=int(z['rooms'][1]),extreme_K=z['rooms'][2:],occupied=x['occupied'],action_digest=ah[i],tank_after_K=z['actual_tank_K']) for i,(z,x) in enumerate(zip(j,b))]
    assert all(z['step']==i and z['stamp']==x['end'] and z['rooms']==[float(x['cold']),float(x['hot']),*x['extreme_K']] and z['weighted_parts'][0]==x['parts']['comfort'] for i,(z,x) in enumerate(zip(j,b)))
    # Native-rejoin per-room occupancy/time identity independently established over
    # the complete original exposed replay; archive does not retain per-tick hashes.
    raw={n:json.loads((p/'receipt.json').read_text()) for n,p in paths.items()}
    c=raw['combined'];assert c['notebook_sha256']=='e039a92ee91e8e152b9e8698809689fbe5f424efd2fdb4e8773bbecf2fb5d3a2' and c['seed']==701613
    assert c['initial_inventory']==rr['initial_inventory']
    whole={n:metrics(z) for n,z in r.items()};opening={n:metrics(z[1151:]) for n,z in r.items()}
    for n,d in raw.items():
        whole[n].update(raw_kWh=d['raw_meter'],terminal_tank_K=r[n][-1]['tank_after_K'],terminal_sensible_inventory=d.get('terminal_inventory'))
    whole['rejoin'].update(raw_kWh=None,terminal_tank_K=j[-1]['actual_tank_K'],terminal_sensible_inventory=None)
    opening['combined']['raw_kWh']=c['opening_raw_meter']
    for n in r:
        whole[n]['action_diff_vs_v68']=sum(z['action_digest']!=x['action_digest'] for z,x in zip(r[n],b))
        for row in (whole[n],opening[n]):
            ref=whole['native68'] if row is whole[n] else opening['native68']
            row['delta_pct_vs_v68']={k:pct(ref[k],row[k]) for k in (*K,'loss')}
    gates={}
    for n in r:
        if n=='native68':continue
        gates[n]={period:{k:(z[n][k]<z['native68'][k] if k in ('energy','carbon') else z[n][k]<=z['native68'][k]) for k in (*K,'loss','cold','hot','worst_cold_K','worst_hot_K')} for period,z in (('whole',whole),('opening',opening))}
    com=r['combined']; tail={n:roomtails(z[1151:],com[1151:]) for n,z in r.items() if n!='rejoin'}
    assert tail['combined']==c['opening_room_tails']
    opening_room_changes={room:[v-x for v,x in zip(q,tail['native68'][room])] for room,q in tail['combined'].items()};flagged={r:v for r,v in opening_room_changes.items() if any(q>0 for q in v)}
    room_proof={}
    for t,name in [(1011,'room_70'),(1159,'room_47')]:
        event={}
        for n in paths:
            z=r[n][t]; actual=z['actual_room'].get(name)
            if actual is None:
                a=z['all_room_temps'][name];v=com[t]['all_room_scored'][name];actual={'K':a,'n':v[1],'lo':v[2],'hi':v[3],'occupancy_and_bounds_inferred_from_matched_trace':True}
            event[n]=actual
        event['rejoin']=j[t]['target_rooms'].get(name)
        room_proof[f'{name}_t{t}']=event
    room70={n:{'max_hot_K':max([max(0.,z['actual_room']['room_70']['K']-z['actual_room']['room_70']['hi']) for z in rows if z['actual_room']['room_70']['n']>0.]+[0.]),'max_cold_K':max([max(0.,z['actual_room']['room_70']['lo']-z['actual_room']['room_70']['K']) for z in rows if z['actual_room']['room_70']['n']>0.]+[0.])} for n,rows in r.items() if n!='rejoin'}
    room70['rejoin']={'max_hot_K':max(z['target_rooms'].get('room_70',{}).get('hot',0.) for z in j),'max_cold_K':max(z['target_rooms'].get('room_70',{}).get('cold',0.) for z in j)}
    n_ver=[z['vacancy_actual_evaluation'] for z in com if 'vacancy_actual_evaluation' in z];assert len(n_ver)==1160
    counts={k:sum(z[k] for z in n_ver) for k in ('native_proposals','applied_vacancies','native_false_occupied','applied_false_occupied','native_true_vacancies','applied_true_vacancies','actual_false_retracted','actual_true_vacancy_retracted')};counts.update(supported_steps=com[-1]['model_supported_steps'],unsupported_steps=com[-1]['model_unsupported_steps'],veto_calls=com[-1]['guard_calls'],veto_rooms=com[-1]['guard_room_actions'])
    result={'scope':'one previously exposed diagnostic prefix, no tuning/promotion/validation','steps':1160,'full':whole,'opening':opening,'per_arm_strict_component_and_global_tail_gates_vs_v68':gates,'all_new_and_old_occ_hashes_exact_except_rejoin_verified_full_run':True,'opening_per_room_tail_deltas_vs_v68':opening_room_changes,'opening_rooms_with_any_regression_vs_v68':flagged,'opening_tick_trace':[dict(t=t,end=b[t]['end'],native68_hot=b[t]['hot'],orig70_hot=r['orig70'][t]['hot'],learned_orig70_hot=r['learned_orig70'][t]['hot'],rejoin_hot=r['rejoin'][t]['hot'],combined_hot=com[t]['hot']) for t in range(1151,1160)],'events':room_proof,'room70_occupied_peaks':room70,'raw_meter_and_inventory_caveats':'Earlier rejoin 8640 trace contains exact weighted and tail rows but only final cumulative physical meters, so exact 1160 rejoin raw and CV/slab inventory are not archived. Prior other prefix arms have raw meter receipts but no final CV/slab inventory. Do not infer missing values. New combined start/end measured inventory and opening meters are exact. Rejoin room47 exact scored K not archived, but actual aggregate hot count known.','start_inventory':c['initial_inventory'],'combined_rejoin_counters':c['last_rejoin_counters'],'rejoin_parent_prefix_counters':{k:j[-1][k] for k in ('hold_steps','rejoin_wait_steps','denied_steps','actual_service_gap_steps','max_active_gap_K','unverified_gap_steps','inverse_compensation_steps','max_inverse_model_error_kW','retained_floor_K')},'vacancy_verifier_trace_counts':counts,'actions_diff_vs_rejoin_parent':sum(z['action_digest']!=x['action_digest'] for z,x in zip(com,r['rejoin'])),'action_diff_vs_learned_orig70':sum(z['action_digest']!=x['action_digest'] for z,x in zip(com,r['learned_orig70'])),'source_receipts_sha256':{**{n:sha(p/'receipt.json') for n,p in paths.items()},'rejoin':sha(jr/'receipt.json')}}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('opening_per_room_tail_deltas_vs_v68','events','opening_rooms_with_any_regression_vs_v68')},indent=2))
if __name__=='__main__':main()
