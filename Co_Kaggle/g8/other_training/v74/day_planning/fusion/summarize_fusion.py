"""Aggregate-only exact paired V74 fused day-planning replay."""
import argparse,json
from pathlib import Path
import numpy as np
from compare import pair,CASES,TERMS
from tail_detail import detail
import v73_metrics as M
H=Path(__file__).parent
def opening_metrics(b,c,index,case):
    r=next(x for x in M.read(index)['records'] if x['scenario']['id']==case)
    with np.load(index.parent/r['relative_npz'],allow_pickle=False) as t:
        assert M.sha(index.parent/r['relative_npz'])==r['data_sha256']
        day=(t['decision_time'][:2592].astype('datetime64[m]')+np.timedelta64(5,'m')).astype('datetime64[D]')
    with np.load(b.with_suffix('.private-npz.npz'),allow_pickle=False) as a,np.load(c.with_suffix('.private-npz.npz'),allow_pickle=False) as z:
        x,y=a['rooms'],z['rooms'];assert np.array_equal(a['room_names'],z['room_names']) and np.array_equal(x[:,:,[0,2,3]],y[:,:,[0,2,3]])
        out={}
        for steps in (3,12):
            mask=np.zeros(len(day),bool);windows=0
            for d in np.unique(day):
                ix=np.flatnonzero(day==d);j=ix[np.any(x[ix,:,0]>0,axis=1)]
                if len(j) and j[0]+steps<=ix[-1]+1:
                    mask[j[0]:j[0]+steps]=True;windows+=1
            q=detail(x,y,mask,'absolute')
            out[str(steps*5)]=dict(windows=windows,**q)
        return out
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',required=True,type=Path);p.add_argument('--candidate',type=Path,default=H);p.add_argument('--joint',required=True,type=Path);p.add_argument('--v73',required=True,type=Path);p.add_argument('--v72',required=True,type=Path);p.add_argument('--recovery',required=True,type=Path);p.add_argument('--room-event',type=Path);p.add_argument('--protocol',type=Path,default=H/'fusion_protocol.json');p.add_argument('--recovery-tag',default='recovery_both');p.add_argument('--room-tag',default='room_event');p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 comps=[('joint_r3',a.joint,'{case}.json'),('v73',a.v73,'{case}.json'),('v72',a.v72,'result-{case}-v72.json'),(a.recovery_tag,a.recovery,'{case}.json')]
 if a.room_event and all((a.room_event/f'{c}.json').exists() for c in CASES):comps.append((a.room_tag,a.room_event,'{case}.json'))
 out={}
 for name,base,fmt in comps:
    rows=[]
    for c in CASES:
        b=base/fmt.format(case=c);d=a.candidate/f'{c}.json';r=pair(b,d);r['opening']=opening_metrics(b,d,a.index,c)
        z=M.read(d);r['candidate_diagnostics']={k:v for k,v in z['planner_diagnostics'].items() if k.startswith(('day_first','rx_'))}
        rows.append(r)
    m0={k:float(np.mean([r['baseline'][k] for r in rows])) for k in TERMS};m1={k:float(np.mean([r['candidate'][k] for r in rows])) for k in TERMS}
    out[name]=dict(baseline=m0,candidate=m1,relative_pct={k:100*(m1[k]/m0[k]-1) for k in TERMS},qualified_cases=sum(r['passes_joint'] for r in rows),changed_actions=sum(r['changed'] for r in rows),strict_tail_failures=sum(r['tail_failures'] for r in rows),new_gt2=sum(r['material_tails']['absolute']['new_crossing_gt_2_K'] for r in rows),max_pair_increase_K=max(r['material_tails']['absolute']['maximum_increase_K'] for r in rows),
      opening_person_degree_minutes={str(n):dict(native=sum(r['opening'][str(n)]['native_person_degree_minutes'] for r in rows),candidate=sum(r['opening'][str(n)]['candidate_person_degree_minutes'] for r in rows)) for n in (15,60)},pairs=rows)
 result=dict(scope="Exact pinned cross-fit recovery plus causal full-day V72 event opener, known FIT development only. No independent qualification.",protocol_sha256=M.sha(a.protocol),comparisons=out)
 M.write(a.out,result);print(json.dumps({arm:{k:v for k,v in a.items() if k!='pairs'} for arm,a in out.items()},indent=2))
if __name__=='__main__':main()
