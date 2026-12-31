"""Measure distributions of every completed 864-step trial. Group by method and
information regime, count identical command vectors once in unique distribution.
Do not treat simulated/forecast-only plans as measured results."""
import collections,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
r=Path(__file__).parent.resolve();root=r.parent
b=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:864]
B=float(np.mean([x['total']for x in b]));base_c=np.array([v['action']['continuous_action']for v in b],np.float32);base_d=np.array([v['action']['discrete_action']for v in b],np.uint8)
def sha(c,d):return hashlib.sha256(c.tobytes()+d.tobytes()).hexdigest()
raw=[];errors=[]
family_map={'phase1':'Initial scaling / feedback','phase2':'Learned response / timing','cycles':'AHU duty cycling','probes':'Score reconstruction probes','phase3':'SAT and feedback sweep','lp_trials':'Relaxed LP schedules','lp_cap_trials':'Capacity-bounded LP','score_trials':'Score-derived schedules','fixed_ahu_trials':'Fixed-AHU LP','beam_trials':'Beam-search planning','beam2_trials':'Tariff-exact beam search','warmup_trials':'Warmup and ILC','milp_trials':'Mixed-integer planning','impulse_trials':'Impulse dynamics','analytic_trials':'Analytic shared geometry','branch_score':'Actual branch search','branch_score_v2':'Actual branch search','impulse_corrected_trials':'Impulse dynamics','fraction_trials':'Score-derived fractions','gradient_trials':'Joint gradient planning','gradient_duty_trials':'Gradient with duty cycling','gradient_fraction_trials':'Reanchored gradient planning','gradient_refine_trials':'Reanchored gradient planning','gradient_final_trials':'Reanchored gradient planning','gradient_last_trials':'Reanchored gradient planning'}
for fn in sorted(r.glob('*/*/summary.json'))+sorted(r.glob('branch*/summary.json')):
 s=json.load(open(fn));batch=fn.relative_to(r).parts[0]
 if batch in ('tail_trials','adaptive_tail_trials'):continue
 z=s.get('params',s.get('config',{}));id=s.get('id',batch)
 if s.get('steps')!=864 or s.get('status')!='complete':
  errors.append(dict(batch=batch,id=id,status=s.get('status'),steps=s.get('steps')));continue
 if 'mean_loss' not in s:continue
 if batch.startswith('branch'):regime=s.get('scope','score_inferred');mode='actual_branch'
 else:
  mode=z.get('mode',s.get('mode'))
  if mode=='oracle' or z.get('plan_mode')=='oracle':regime='hindsight occupancy oracle'
  elif z.get('plan_mode') in ('score_probe','random_probe'):regime='exploratory score probe'
  elif z.get('plan_mode')=='score_inferred':regime='score-inferred hindsight'
  else:regime='public-log / historical commands'
 if regime=='score_inferred':regime='score-inferred hindsight'
 if regime=='oracle':regime='hindsight occupancy oracle'
 trace=[json.loads(l)for l in (fn.parent/'trace.jsonl').open()];assert len(trace)==864
 assert all(q['timestamp']==z0['timestamp'] for q,z0 in zip(trace,b)),str(fn)
 c=np.asarray([q['action']['continuous_action']for q in trace],np.float32);d=np.asarray([q['action']['discrete_action']for q in trace],np.uint8)
 assert c.shape==(864,71) and d.shape==(864,4) and np.isfinite(c).all() and (abs(c)<=1.000001).all() and np.isin(d,[0,1]).all()
 loss=np.asarray([[q[k]for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh')] +[q['peak_K']]for q in trace],np.float64)
 assert np.isclose(loss[:,0].mean(),s['mean_loss'],atol=2e-10)
 nchanged=np.count_nonzero(np.any(c!=base_c,axis=1)|np.any(d!=base_d,axis=1))
 raw.append(dict(id=id,batch=batch,family=family_map.get(batch,batch),regime=regime,mode=mode,loss=float(loss[:,0].mean()),energy=float(loss[:,1].mean()),carbon=float(loss[:,2].mean()),comfort=float(loss[:,3].mean()),fan_kWh=float(loss[:,4].sum()),chiller_kWh=float(loss[:,5].sum()),peak_K=float(loss[:,6].max()),changed_callbacks=int(nchanged),delta_vs_V81_pct=100*(loss[:,0].mean()/B-1),sha=sha(c,d),path=str(fn.parent.relative_to(r)),_c=c,_d=d,_loss=loss))
raw.sort(key=lambda q:q['loss'])
def public(s):return {k:v for k,v in s.items()if not k.startswith('_')}
unique={}
# If numerical sham differences exist for identical vectors, use median score
# for group distributions, and retain every raw receipt.
for x in raw:unique.setdefault(x['sha'],[]).append(x)
uniq=[sorted(v,key=lambda q:q['loss'])[len(v)//2]for v in unique.values()]
def stats(rr):
 vals=np.array([x['loss']for x in rr]);best=min(rr,key=lambda q:q['loss'])
 return dict(runs=len(rr),unique=len(set(x['sha']for x in rr)),min=float(vals.min()),p10=float(np.quantile(vals,.1)),median=float(np.median(vals)),p90=float(np.quantile(vals,.9)),max=float(vals.max()),below_V81=int((vals<B).sum()),at_goal=int((vals<=.005).sum()),best=best['id'])
res={'reference_loss':B,'target':.005,'raw':stats(raw),'unique_distribution':stats(uniq),'best':public(raw[0]),'groups':{},'failed_or_incomplete':errors}
for key in ('regime','family'):
 res['groups'][key]={k:stats([x for x in raw if x[key]==k])for k in sorted(set(x[key]for x in raw))}
for mode in ('score-inferred hindsight','public-log / historical commands','hindsight occupancy oracle'):
 q=[x for x in raw if x['regime']==mode]
 if q:res[mode+'_best']=public(min(q,key=lambda x:x['loss']))
gap=B-.005;best=raw[0];res['target_gap']={'original_gap':gap,'remaining_mean':best['loss']-.005,'remaining_sum':(best['loss']-.005)*864,'fraction_original_gap_closed':(B-best['loss'])/gap,'minimum_energy_carbon_reduction':max(0,best['loss']-.005-best['comfort'])}
with (r/'all_trajectories.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(public(raw[0])));w.writeheader();w.writerows(public(x)for x in raw)
(r/'distribution.json').write_text(json.dumps(res,indent=2))
if '--pack' in sys.argv:
 # Float32 normalized commands exactly the gateway contract; loss float64
 # preserves computed scores. Every trial, including duplicate commands,
 # is retained. Per-run identifier from matching CSV, no hidden labels.
 ids=np.array([q['batch']+'/'+q['id'] for q in raw])
 np.savez_compressed(r/'all_trajectories.npz',ids=ids,continuous_action=np.stack([q['_c']for q in raw]),discrete_action=np.stack([q['_d']for q in raw]),loss_components=np.stack([q['_loss']for q in raw]),loss_component_names=np.array(['total','energy','carbon','comfort','fan_kWh','chiller_kWh','peak_K']),timestamps=np.array([q['timestamp']for q in b]),reference_continuous_action=base_c,reference_discrete_action=base_d)
 with np.load(r/'all_trajectories.npz',allow_pickle=False)as v:
  assert v['continuous_action'].shape==(len(raw),864,71) and all(sha(c,d)==q['sha']for c,d,q in zip(v['continuous_action'],v['discrete_action'],raw))
  assert np.allclose(v['loss_components'][:,:,0].mean(1),[q['loss']for q in raw],rtol=0,atol=1e-14)
 # Best traces with all public readings; aggregate evaluator score is retained, no hidden labels.
 meta=json.load(open(root/'delayed/meta.json'))
 for label,pick in [('best',raw[0]),('best_score_inferred',min([q for q in raw if q['regime']=='score-inferred hindsight'],key=lambda q:q['loss']))]:
  rows=[json.loads(l)for l in (r/pick['path']/'trace.jsonl').open()]
  np.savez_compressed(r/(label+'_readings.npz'),public_obs=np.array([q['public_obs']for q in rows],np.float32),room_temp=np.array([q['room_temp']for q in rows],np.float32),observation_field_names=np.array(meta['observation_field_names']),continuous_action=pick['_c'],discrete_action=pick['_d'],loss_components=pick['_loss'],timestamps=np.array([q['timestamp']for q in b]))
 np.savez_compressed(r/'reference_readings.npz',public_obs=np.array([q['public_obs']for q in b],np.float32),room_temp=np.array([q['room_temp']for q in b],np.float32),observation_field_names=np.array(meta['observation_field_names']),continuous_action=base_c,discrete_action=base_d,timestamps=np.array([q['timestamp']for q in b]),loss_components=np.array([[q[k]for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh')]+[q['peak_excursion']]for q in b]))
 # Daily and hourly measured comparison for best and V81. Trace with readings
 # supplied in full for best, best non-oracle and baseline separately.
 cols=['mode','timestamp','steps','total','energy','carbon','comfort','fan_kWh','chiller_kWh','peak_K']
 picks=[best]
 non=[x for x in raw if x['regime']=='score-inferred hindsight']
 if non and min(non,key=lambda x:x['loss']) is not best:picks.append(min(non,key=lambda x:x['loss']))
 xref=np.array([[q[k]for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh')]+[q['peak_excursion']]for q in b])
 for L,name in [(13,'hourly'),(10,'daily')]:
  with (r/(name+'_best.csv')).open('w',newline='')as f:
   writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
   for mode,loss in [('V81',xref)]+[(x['id'],x['_loss'])for x in picks]:
    keys=np.array([q['timestamp'][:L]for q in b])
    for key in sorted(set(keys)):
     qq=loss[keys==key];writer.writerow(dict(mode=mode,timestamp=key,steps=len(qq),**dict(zip(cols[3:9],qq[:,:6].sum(0))),peak_K=qq[:,6].max()))
print(json.dumps(res,indent=2))
