"""One experimental standby-rejoin run on an already-exposed Denver/A1 development case.

Exact known comparator receipts, commands and reward metrics are evaluation only.
No simulator truth enters the notebook or chooses an action.
"""
from pathlib import Path
import math,json,os,sys,random,re,hashlib,struct,argparse,time,csv,gzip
from collections import Counter
import numpy as np
W=Path(__file__).resolve().parent
REPO=Path(os.environ.get('CO_AMAP_ROOT','/tmp/v68-value-repo'))
DATA=REPO/'Co_Kaggle/g8/competition_material/Data'
sys.path[:0]=[str(REPO),str(DATA)]
from Co_Kaggle.g8.rl.common import simulator as sim
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
from Co_Kaggle.g8.rl.p24.research.shared_plant.inventory import inventory_kwh
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('case',choices=('denver','atlanta'));p.add_argument('--steps',type=int);a=p.parse_args()
if a.case=='denver':
 scenario='building_train_5/denver_3';steps=a.steps or 1180;seed=701613;assert 1<=steps<=8640
 old=Path(os.environ['V70_OLD_DENVER'])
 oldr=json.loads((old/'receipt.json').read_text()); assert oldr['scenario']==scenario and oldr['version']==68
 cfg=DATA/'smart_buildings/training_scenarios'/scenario/'config.gin';assert sha(cfg)==oldr['input_sha256'][str(cfg.relative_to(DATA))]
 with gzip.open(old/'trace.csv.gz','rt') as f:legacy=list(csv.DictReader(f))[:steps]
 expected=[q['action_sha256'] for q in legacy];step_info=legacy
else:
 scenario='building_train_1/atlanta_2';steps=a.steps or 1152;seed=440031;assert steps==1152
 old=Path(os.environ['V70_OLD_ATLANTA'])
 oldr=json.loads((old/'receipt.json').read_text());assert oldr['scenario']==scenario and oldr['steps']==1152 and oldr['date']=='2023-04-04 06:00'
 cfg=old/'config.gin';assert sha(cfg)==oldr['config_sha']
 expected=json.loads((old/'actions.json').read_text());step_info=None
out=W/(a.case+'-'+str(steps));out.mkdir(exist_ok=False)
original=DATA/'smart_buildings/training_scenarios'/scenario/'config.gin'
path=W/'rejoin.ipynb';case_hash=sha(path);assert case_hash=='69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1'
assert oldr.get('source_sha256',oldr.get('notebook_sha'))=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
random.seed(seed);np.random.seed(seed);t0=time.monotonic();os.chdir(DATA)
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,original.parent);ac=env.action_spec();policy=sim.load_controller(68,path=path)(meta,ac)
actor=policy.actor
raw=env.get_reward_info_and_response
rec=[]
def capture(*a,**kw):
 x=raw(*a,**kw);rec.append(x);return x
env.get_reward_info_and_response=capture
ob,_=env.reset();rec.clear();actual_start=env.building.current_timestamp.isoformat()
if step_info is not None:assert actual_start==oldr['start']
else:assert env.building.current_timestamp.strftime('%Y-%m-%d %H:%M')==oldr['date']
initial_inventory=inventory_kwh(env.building.simulator)
meters=SimulatorEnergy();tot=np.zeros(3);occ=hashlib.sha256();acth=[];occ_rooms=0;by_room={};by_open={};tails={k:np.zeros(4) for k in ('whole','opening')};vacant_steps=0;opening_left=0;opened_day=None
matches=0;parts_equal=0;first_action_diff=None
def update(dic,room,c,h):
 s=dic.setdefault(room,np.zeros(4));s[0]+=c>0;s[1]+=h>0;s[2]=max(s[2],c);s[3]=max(s[3],h)
def fmt(dic):return {k:v.tolist() for k,v in dic.items()}
with (out/'trace.jsonl').open('w') as f:
 for i in range(steps):
  act=sim.validate_action(policy.get_action(ob),ac)
  ah=hashlib.sha256(act['continuous_action'].astype('<f4',copy=False).tobytes()+act['discrete_action'].astype('<i4',copy=False).tobytes()).hexdigest()
  matches+=int(ah==expected[i]);acth.append(ah)
  if first_action_diff is None and ah!=expected[i]:first_action_diff=i
  ob,rew,done,trunc,_=env.step(act);assert len(rec)==1 and (not (done or trunc) or i+1==steps);info,r=rec.pop()
  parts=sim.weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
  vals=np.array([parts[k] for k in ['comfort','energy','carbon']]);assert math.isclose(vals.sum(),-rew,rel_tol=1e-5,abs_tol=1e-7)
  tot+=vals;meters.update(info);stamp=info.end_timestamp.ToJsonString();day=env.building.current_timestamp.date().isoformat()
  Z=sorted(info.zone_reward_infos.items());occupied=[k for k,z in Z if z.average_occupancy>0]
  occ_rooms+=len(occupied)
  if step_info is not None:
   prev=step_info[i];assert prev['utc_end']==stamp and len(occupied)==int(prev['occupied_rooms'])
   parts_equal+=int(all(float(prev[k])==parts[k] for k in ('energy','carbon','comfort')) and float(prev['reward'])==rew)
   opening=bool(int(prev['opening_hour']));occ.update(stamp.encode()+b'\0')
  else:
   if len(occupied) and vacant_steps>=12 and opened_day!=day:opening_left=12;opened_day=day
   vacant_steps=0 if occupied else vacant_steps+1;opening=opening_left>0;opening_left=max(0,opening_left-1)
  row=np.zeros(4);target_rooms={}
  for k,z in Z:
   occ.update(k.encode()+b'\0'+struct.pack('!d',z.average_occupancy))
   if z.average_occupancy<=0:continue
   c=max(0,z.heating_setpoint_temperature-z.zone_air_temperature);h=max(0,z.zone_air_temperature-z.cooling_setpoint_temperature)
   row[0]+=c>0;row[1]+=h>0;row[2]=max(row[2],c);row[3]=max(row[3],h)
   update(by_room,k,c,h)
   if opening:update(by_open,k,c,h)
   if k in ('room_58','room_70') and a.case=='denver':target_rooms[k]={'K':z.zone_air_temperature,'n':z.average_occupancy,'cold':c,'hot':h}
  for period in ['whole']+(['opening'] if opening else []):
   v=tails[period];v[:2]+=row[:2];v[2:]=np.maximum(v[2:],row[2:])
  if step_info is not None and ah==expected[i] and first_action_diff is None:
   assert parts_equal==i+1
   assert [float(prev[k]) for k in ('cold','hot','worst_cold_K','worst_hot_K')]==row.tolist()
  note={'step':i,'stamp':stamp,'native_action_match':ah==expected[i],'weighted_parts':vals.tolist(),'actual_tank_K':float(env.building.simulator.hvac.hot_water_system._heat_source._current_temperature),
        'sensed_tank_K':float(actor.ctx_tank),'water_command_K':float(actor.last_tank_cmd),'rooms':row.tolist(),'target_rooms':target_rooms,'opening':opening,'hold_steps':actor.tank_hold_steps,'denied_steps':actor.join_denied_steps,
        'native_cycle_evidence':actor._join_lead.native_full,'afterhold_evidence':actor._join_lead.adverse_after_hold,'native_partial_evidence':actor._join_lead.native_other,'reference_tank_K':actor._service_reference,'actual_service_gap_steps':actor.join_active_gap_steps,'max_active_gap_K':actor.join_max_active_gap_K,'unverified_gap_steps':actor.join_unverified_steps,'rejoin_wait_steps':actor.join_wait_steps,'retained_floor_K':actor.join_max_floor_K,'inverse_compensation_steps':actor.service_compensated_steps,'max_inverse_model_error_kW':actor.service_max_coil_error_kw}
  f.write(json.dumps(note,allow_nan=False)+'\n')
  if (i+1)%288==0 or i+1 in (1180,4370,steps):
   f.flush()
   q={'steps':i+1,'action_matches':matches,'reward_matches':parts_equal,'mean_loss':float(tot.sum()/(i+1)),'meters':meters.report(),'tail':fmt(tails),'hold_steps':actor.tank_hold_steps,'denied_steps':actor.join_denied_steps,'native_cycle_evidence':actor._join_lead.native_full,'afterhold_evidence':actor._join_lead.adverse_after_hold,'native_partial_evidence':actor._join_lead.native_other,'actual_service_gap_steps':actor.join_active_gap_steps,'max_active_gap_K':actor.join_max_active_gap_K,'unverified_gap_steps':actor.join_unverified_steps,'rejoin_wait_steps':actor.join_wait_steps,'retained_floor_K':actor.join_max_floor_K,'inverse_compensation_steps':actor.service_compensated_steps,'elapsed':time.monotonic()-t0}
   (out/'progress.json').write_text(json.dumps(q,indent=2));print({k:v for k,v in q.items() if k not in ('native_cycle_evidence','afterhold_evidence','rejoin_events')},flush=True)
terminal_inventory=inventory_kwh(env.building.simulator);end=env.building.current_timestamp.isoformat();env.close()
res=dict(case=scenario,steps=steps,seed=seed,notebook_sha=case_hash,cfg_sha=sha(cfg),cmp_receipt_sha=sha(old/'receipt.json'),original_action_matches=matches,first_action_divergence=first_action_diff,baseline_reward_matches=parts_equal,loss=float(tot.sum()/steps),weighted_parts=(tot/steps).tolist(),meters=meters.report(),occupied_roomsteps=occ_rooms,occ=occ.hexdigest(),actions=hashlib.sha256(''.join(acth).encode()).hexdigest(),start=actual_start,end=end,hold_steps=actor.tank_hold_steps,denied_steps=actor.join_denied_steps,native_cycle_evidence=actor._join_lead.native_full,afterhold_evidence=actor._join_lead.adverse_after_hold,native_partial_evidence=actor._join_lead.native_other,actual_service_gap_steps=actor.join_active_gap_steps,max_active_gap_K=actor.join_max_active_gap_K,unverified_gap_steps=actor.join_unverified_steps,rejoin_wait_steps=actor.join_wait_steps,retained_floor_K=actor.join_max_floor_K,inverse_compensation_steps=actor.service_compensated_steps,max_inverse_model_error_kW=actor.service_max_coil_error_kw,rejoin_events=actor.join_events,tail=fmt(tails),by_room=fmt(by_room),by_room_opening=fmt(by_open),initial_inventory=initial_inventory,end_inventory=terminal_inventory,elapsed=time.monotonic()-t0)
(out/'receipt.json').write_text(json.dumps(res,indent=2));(out/'actions.json').write_text(json.dumps(acth));assert sha(path)==case_hash
print({k:v for k,v in res.items() if k not in ('by_room','by_room_opening','native_cycle_evidence','afterhold_evidence','rejoin_events')},flush=True)
