"""Compare only the explicitly reopened Denver5 complete stock replay.
Different phase labels and local evaluator output-counter hashes are expected;
physical config, simulator, full occupancy/time, input and room hashes must align.
Produces descriptive terminal inventory and strict safety gate, never a new blind claim.
"""
import argparse,csv,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
SCENARIO='building_train_5/denver_3'
KEYS=('scenario','steps','full_episode','start','end','terminated','truncated','simulator_source_tree_sha256','input_sha256','versions','occupancy_and_time_sha256','opening_hour_windows')
PIN68='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
PIN70='1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce'
PINR2='d2dad1764bbc6a51b06e0da5f0d8b41591180698fccd805c3f79e2fb309c2008'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,pin):
 r=json.loads((p/'receipt.json').read_text());t=json.loads((p/'terminal.json').read_text());assert r['scenario']==SCENARIO and r['steps']==8640 and r['full_episode'] and r['source_sha256']==pin
 assert t['receipt_sha256']==sha(p/'receipt.json') and t['scenario']==SCENARIO and t['steps']==8640 and t['source_sha256']==pin and t['benchmark_sha256']==r['bench_sha256']
 with gzip.open(p/'trace.csv.gz','rt') as f:rows=list(csv.DictReader(f));assert len(rows)==8640
 # Verify independent trace score and aggregate room diagnostics against receipt.
 for k in ('energy','carbon','comfort'):assert math.isclose(math.fsum(float(x[k]) for x in rows)/8640,r[k],rel_tol=1e-8,abs_tol=1e-10)
 assert math.isclose(-math.fsum(float(x['reward']) for x in rows)/8640,r['loss'],rel_tol=1e-8,abs_tol=1e-10)
 for period,v in [('all',rows),('opening_hour',[x for x in rows if int(x['opening_hour'])])]:
  q=r['room_safety'][period];assert q['cold']==sum(int(x['cold']) for x in v) and q['hot']==sum(int(x['hot']) for x in v) and q['occupied_room_steps']==sum(int(x['occupied_rooms']) for x in v)
  for k in ('worst_cold_K','worst_hot_K'):assert q[k]==max([0.]+[float(x[k]) for x in v])
 # Check room summaries' maxima/counts; actual room IDs per tick are not in stock trace.
 by=r['by_room'];q=r['room_safety']['all'];assert q['occupied_room_steps']==sum(x[0] for x in by.values()) and q['cold']==sum(x[1] for x in by.values()) and q['hot']==sum(x[2] for x in by.values())
 assert q['worst_cold_K']==max(x[3] for x in by.values()) and q['worst_hot_K']==max(x[4] for x in by.values())
 return r,t,rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v68',type=Path,required=True);p.add_argument('--v70',type=Path,required=True);p.add_argument('--revised',type=Path,required=True);a=p.parse_args();arms={k:read(path,pin) for k,path,pin in [('v68',a.v68,PIN68),('v70',a.v70,PIN70),('revised',a.revised,PINR2)]};b,bt,br=arms['v68'];out={}
 for name,(r,t,rows) in arms.items():
  assert all(r[k]==b[k] for k in KEYS),(name,'unpaired')
  assert t['start']==bt['start'] and t['last_utc']==bt['last_utc'] and t['inventory_code_sha256']==bt['inventory_code_sha256'];assert r['room_stats_columns']==b['room_stats_columns'] and r['by_room'].keys()==b['by_room'].keys()
  for i,(x,y) in enumerate(zip(rows,br)):
   assert int(x['step'])==i and all(x[k]==y[k] for k in ('step','utc_end','occupied_rooms','opening_hour')),(name,i,'occupancy/time drift')
   if i<658:assert all(x[k]==y[k] for k in ('action_sha256','reward','energy','carbon','comfort')),(name,i,'early action drift')
  f=next((i for i,(x,y) in enumerate(zip(rows,br)) if x['action_sha256']!=y['action_sha256']),None);count=sum(x['action_sha256']!=y['action_sha256'] for x,y in zip(rows,br))
  d={k:r[k]-b[k] for k in ('loss','energy','carbon','comfort','total_raw_kwh')};d['relative_loss_reduction']=1-r['loss']/b['loss']
  ds={period:{k:r['room_safety'][period][k]-b['room_safety'][period][k] for k in ('cold','hot','worst_cold_K','worst_hot_K')} for period in ('all','opening_hour')}
  rb=r['by_room'];bb=b['by_room'];assert all(rb[z][0]==bb[z][0] for z in rb)
  regress={k:{'count':sum(rb[z][i]>bb[z][i] for z in rb),'top_delta':max(rb[z][i]-bb[z][i] for z in rb)} for i,k in ((1,'cold_count'),(2,'hot_count'),(3,'worst_cold_K'),(4,'worst_hot_K'))}
  ti=t['end']['sensible_inventory_kwh_above_294K'];bi=bt['end']['sensible_inventory_kwh_above_294K'];inventory={k:ti[k]-bi[k] for k in ('cvs','interior_mass','tank')}
  for z in t['last_rooms']:assert all(t['last_rooms'][z][k]==bt['last_rooms'][z][k] for k in ('occupants','lower_K','upper_K'))
  peak_c=max(rows,key=lambda x:float(x['worst_cold_K']));peak_h=max(rows,key=lambda x:float(x['worst_hot_K']));
  out[name]={'metrics':{k:r[k] for k in ('loss','energy','carbon','comfort','total_raw_kwh','kwh','room_safety')},'delta_vs_v68':d,'room_safety_delta_vs_v68':ds,'strict_global_and_opening_room_nonregression':all(v<=0. for q in ds.values() for v in q.values()),'per_room_regression_diagnostics_not_global_gate':regress,'terminal':{'tank_K':t['end']['tank_K'],'inventory_delta_vs_v68_kwh':inventory,'room_min_delta_K':min(t['last_rooms'][z]['temp_K']-bt['last_rooms'][z]['temp_K'] for z in t['last_rooms']),'room_max_delta_K':max(t['last_rooms'][z]['temp_K']-bt['last_rooms'][z]['temp_K'] for z in t['last_rooms'])},'actual_changed_actions':count,'first_action_change':f,'room58_full_stats':rb['room_58'],'room70_full_stats':rb['room_70'],'focus_step1011':rows[1011],'focus_step4320':rows[4320],'actual_worst_cold_trace_row':peak_c,'actual_worst_hot_trace_row':peak_h,'counters':{k:r.get(k) for k in ('tank_hold_steps','service_compensated_steps','service_max_reference_gap_K','service_max_coil_error_kw')}}
 print(json.dumps({'scope':'Completed stock Denver5 reopened development only. No independent panel or 10% general claim. Physical pairing verified across changed source/phase; no per-tick room ID inferred from aggregate trace alone.','input_receipt_sha256':{k:sha(path/'receipt.json') for k,path in [('v68',a.v68),('v70',a.v70),('revised',a.revised)]},'occupancy_time_and_config_match':True,'arms':out,'v67_shadow_exact':b.get('shadow_67')},indent=2,allow_nan=False))
if __name__=='__main__':main()
