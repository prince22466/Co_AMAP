"""Public action coverage; counts lower-SAT headroom, not feasible counterfactuals."""
import argparse,collections,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--archive',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
contract=json.loads((a.archive/'full_io/contract.json').read_text())
obs={x['id']:i for i,x in enumerate(contract['observations'])}
ci={x['command']:x['index'] for x in contract['actions']['continuous']}
di={x['command']:x['index'] for x in contract['actions']['discrete']}
counter=collections.Counter();sat_hist=collections.Counter()
for line in (a.archive/'full/trace.jsonl').open():
 q=json.loads(line);x=q['request']['readings_native'];cmd=q['gateway_action']
 if x[obs['num_occupants']]<=0 or x[obs['comfort_mode_now']]<.5:continue
 for ahu in contract['building']['ahu_zone_assignments']:
  if not cmd['discrete_action'][di[ahu+'_supervisor_run_command']]:continue
  sat=295+10*cmd['continuous_action'][ci[ahu+'_supply_air_temperature_setpoint']]
  counter[(ahu,'occupied_running')]+=1
  if sat<=285.000001:counter[(ahu,'at_cold_limit')]+=1
  else:counter[(ahu,'above_cold_limit')]+=1
  sat_hist[(ahu,round(sat,2))]+=1
result={'scope':'Measured final V78 command headroom, not admissible candidate count or counterfactual response.',
        'counts':[{'ahu':g,'event':e,'count':n} for (g,e),n in sorted(counter.items())],
        'sat_histogram':[{'ahu':g,'sat_K':s,'count':n} for (g,s),n in sorted(sat_hist.items())]}
a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
