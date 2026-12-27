"""Paired fictional organizer gateway benchmark; no simulation or score."""
import argparse, json, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from gymnasium import spaces
import gateway_fixture as g

def fixture(n):
    m=g.metadata()
    m['n_continuous_action']=5+2*n
    m['observation_field_names']=m['observation_field_names'][:6]+[f'VAV_{i}_zone_air_temperature_sensor' for i in range(1,n+1)]+m['observation_field_names'][-3:]
    m['ahu_zone_assignments']={'ahu_1':[f'room_{i}' for i in range(1,n+1)]}
    m['zone_action_indices']={f'VAV_{i}':{'supply_air_damper_percentage_command':5+2*(i-1),'reheat_valve_percentage_command':6+2*(i-1)} for i in range(1,n+1)}
    a=spaces.Dict({'continuous_action':spaces.Box(-1,1,shape=(5+2*n,),dtype=np.float32),'discrete_action':spaces.Box(0,1,shape=(2,),dtype=np.int32)})
    return m,a

def run(old,new,n,head,ticks):
    m,space=fixture(n);elapsed=[0.,0.];paired=0;changed=0
    with patch.object(g,'metadata',return_value=m),patch.object(g,'action_space',return_value=space),g.gateway(old,f'slow{n}') as s,g.gateway(new,f'fast{n}') as f:
        water=350.
        for i,k in enumerate(ticks):
            hour=(k%288)/12.
            count=float(head if 7.<=hour<17 else 0.)
            x0=g.obs(k,water=water,people=count,room1=294.,room2=295.,outdoor=278.)
            rooms=(294.1+0.6*np.sin(np.arange(n)*.37+i*.016)).astype(np.float32)
            x=np.concatenate([x0[:6],rooms,x0[-3:]])
            # Exercise invalid room and recovery without injecting nonexistent labels.
            if i in (91,92,225):x[6]=np.nan
            a=[None,None]
            for j in (0,1) if i%2==0 else (1,0):
                start=time.perf_counter()
                a[j]=g.call((s,f)[j],x.copy(),i==0)
                elapsed[j]+=time.perf_counter()-start
            g.parity(a[0],a[1]);paired+=1
            changed+=int(not np.array_equal(a[1]['continuous_action'], np.zeros(5+2*n)))
            water=330.+20.*float(a[0]['continuous_action'][3])
        stats={}
        for name,gg in [('slow',s),('fast',f)]:
            p=gg[0]._policy
            stats[name]={'learned_supported_steps':p.v72_diagnostics.get('learned_supported_steps',0),'diagnostics':p.v72_diagnostics}
        assert stats['slow']==stats['fast'],stats
    return {'rooms':n,'headcount':head,'paired_exact_actions':paired,'slow_ms_per_call':elapsed[0]*1000/paired,'fast_ms_per_call':elapsed[1]*1000/paired,'speedup':elapsed[0]/elapsed[1],'learned_supported_steps':stats['fast']['learned_supported_steps']}

def main():
    q=argparse.ArgumentParser();q.add_argument('no_speed',type=Path);q.add_argument('speed',type=Path);q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    res=[run(a.no_speed,a.speed,n,h,range(start,start+steps)) for n,h,start,steps in [(4,12,0,1152),(8,40,0,576),(16,80,84,240)]]
    x={'scope':'synthetic public organizer gateway, not physical simulator or hosted runtime','cases':res}
    a.out.write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x,indent=2))
if __name__=='__main__':main()
