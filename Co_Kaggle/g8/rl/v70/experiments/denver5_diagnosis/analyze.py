"""Diagnostic-only matched prefix comparisons on archived Denver5, never a new candidate."""
import argparse, csv, gzip, json, math
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent

def rows(path):
    out=[]
    with path.open() as f:
        for line in f:
            if not line.endswith('\n'):break
            out.append(json.loads(line))
    return out

def w(d,k='0'):return d['water'].get(k)
def retained(r):
    a,b=w(r),w(r,'1')
    return a is not None and b is not None and a['returned_K']>b['returned_K']

def changes(a,b):
    if 'cmd_continuous' not in a or 'cmd_continuous' not in b:return None
    return {'continuous':sum(x!=y for x,y in zip(a['cmd_continuous'],b['cmd_continuous'])),
            'discrete':sum(x!=y for x,y in zip(a['cmd_discrete'],b['cmd_discrete']))}

def differences(a,b,r):
    x,y=a['actual_room'][r],b['actual_room'][r]
    return {k:y[k]-x[k] for k in ('K','solver_input_zone_K','reheat_W','actual_supply_K','actual_input_coil_water_K','air_m3_s','water_m3_s','damper_setting','valve_setting','delivered_air_W','delivered_zone_W') if k in x and k in y}
def event(a,b,r):
    return {'step':a['step'],'native_clock':a['native_clock'],'reward_stamp':a['end'],'room':r,'occupants':a['actual_room'][r]['n'],
            'baseline_room':a['actual_room'][r],'candidate_room':b['actual_room'][r],
            'room_and_power_delta':differences(a,b,r),'actual_tanks_before':[a['tank_before_K'],b['tank_before_K']],
            'actual_tanks_after':[a['tank_after_K'],b['tank_after_K']],'water_cmd_same_state':[w(a),w(b,'1'),w(b)],
            'same_state_hold':retained(b),'action_equal':a['action_digest']==b['action_digest'],'cmd_changes':changes(a,b),
            'response_state':{k:[a.get(k,{}).get(r),b.get(k,{}).get(r)] for k in ('actor_state','actor_pending')}}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);a=p.parse_args()
    pairs=list(zip(rows(HERE/'physical68/rows.jsonl'),rows(HERE/'physical70/rows.jsonl')))
    assert all(x['step']==i==y['step'] and x['end']==y['end'] for i,(x,y) in enumerate(pairs))
    lock=[]
    for i,(x,y) in enumerate(pairs):
        if retained(y):
            if not lock or lock[-1][1]!=i-1:lock.append([i,i])
            else:lock[-1][1]=i
    def earliest(pred):
        return next((i for i,(x,y) in enumerate(pairs) if pred(x,y)),None)
    out={'rows_available':len(pairs),'is_complete_diagnostic':len(pairs)==4370,'first_action_divergence':earliest(lambda x,y:x['action_digest']!=y['action_digest']),
         'first_tank_divergence':earliest(lambda x,y:x['tank_after_K']!=y['tank_after_K']),
         'first_room58_divergence':earliest(lambda x,y:x['actual_room']['room_58']['K']!=y['actual_room']['room_58']['K']),
         'first_room70_divergence':earliest(lambda x,y:x['actual_room']['room_70']['K']!=y['actual_room']['room_70']['K']),
         'same_state_retention_spells':lock,'targets':{}}
    for r,ii in [('room_70',1011),('room_58',4320)]:
        k='heat' if r=='room_58' else 'hot'
        if len(pairs)<=ii:continue
        targets=[i for i,(x,y) in enumerate(pairs[:ii+1]) if abs(y['actual_room'][r]['K']-x['actual_room'][r]['K'])>1e-4]
        preceding_same_tank=next((i for i in range(ii,-1,-1) if abs(pairs[i][0]['tank_after_K']-pairs[i][1]['tank_after_K'])<.01),None)
        first_post_div=earliest(lambda x,y:x['actual_room'][r]['reheat_W']!= y['actual_room'][r]['reheat_W'])
        out['targets'][r]={'peak':event(*pairs[ii],r),'first_reheat_difference':first_post_div,'temperature_differences_begin':targets[0] if targets else None,
                            'latest_same_tank_before_peak':preceding_same_tank,
                            'nearby_same_state_holds':[z for z in lock if z[0]<=ii and z[1]>=ii-288],
                            'preceding_events':[event(*pairs[j],r) for j in range(max(0,ii-18),min(len(pairs),ii+4))]}
    if a.out:a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    else:print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
