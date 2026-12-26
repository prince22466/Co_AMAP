"""Retrospective oracle AHU running support, labels only: not energy savings."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np

def main(index,output):
 p=Path(index); reg=json.loads(p.read_text()); rows=[]
 for r in reg['records']:
  sc=r['scenario']; assert sc['split']=='train'; assert r['notebook_sha256']=='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'; npz=p.parent/r['relative_npz']; assert hashlib.sha256(npz.read_bytes()).hexdigest()==r['data_sha256']
  with np.load(npz,allow_pickle=False) as f:
   tt=f['decision_time'].astype('datetime64[m]'); assert (np.diff(tt)==np.timedelta64(5,'m')).all(); c=Counter(); counts=f['count_now']; assert np.array_equal(f['count_action'][:-2],counts[2:]); names=list(f['feature_names']); X=f['X']; G=f['global_X']; gn=list(f['global_feature_names']);
   i=names.index('previous1_ahu_run'); v=names.index('previous1_valve_cmd'); m=names.index('measured_K'); outdoor=names.index('outdoor_K'); low=G[:,gn.index('comfort_low_K')]; high=G[:,gn.index('comfort_high_K')]
   for ahu in np.unique(f['ahu_index']):
    z=np.flatnonzero(f['ahu_index']==ahu); aa=X[1:,z,i]; assert np.all(aa==aa[:,0,None]); run=aa[:,0]>0.5; pop=counts[:,z].sum(axis=1)>0; n=len(pop)-2-24; pop_action=pop[2:2+n]; current=run[:n]; c['running_ahu_ticks']+=int(current.sum()); c['running_ahu_empty_now']+=int((current&~pop_action).sum())
    for minutes in (30,60,120):
     h=minutes//5
     windows=np.lib.stride_tricks.sliding_window_view(pop,h+1)[2:2+n]; mask=current & ~windows.any(axis=1); c[f'running_empty_next_{minutes}m']+=int(mask.sum());
     temp=X[:n,z,m]; stable=np.all((temp>=low[:n,None])&(temp<=high[:n,None]),axis=1); c[f'running_empty_next_{minutes}m_all_rooms_in_band_now']+=int((mask&stable).sum())
     # Signed actuator proxy: actual reheat > 0% corresponds normalized valve > -1.
     valve=X[1:n+1,z,v]; reheat=np.any(valve>-1.+1e-5,axis=1); c[f'running_empty_next_{minutes}m_any_reheat_command']+=int((mask&reheat).sum());
   rows.append(dict(case=sc['id'],climate=sc['climate'],**{k:int(a) for k,a in c.items()}))
 total=Counter()
 for r in rows:total.update({k:v for k,v in r.items() if isinstance(v,int)})
 out=dict(scope='Known-FIT only, all 21-day prefixes except last 26 ticks (same common support). Current issued run t recovered from previous1 at t+1; true reward-aligned occupancy t+2 inclusive to requested horizon; all room measured temperatures at t. Counts are AHU-ticks, not energy, labels unavailable to policy. No actual action changes.',cases=rows,totals=dict(total));Path(output).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['totals'],indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('index');p.add_argument('output');a=p.parse_args();main(a.index,a.output)
