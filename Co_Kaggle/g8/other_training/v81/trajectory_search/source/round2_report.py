"""Round-2 results: actual complete simulator trajectories only, exact vectors,
readings, costs, and separately labelled physical proxy and hypothetical tests.
Keeps round 1 immutable; combines both distributions without double counting.
"""
import csv,json,hashlib,zipfile,sys,collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).parent.resolve();root=r.parent;out=root/'round2_deliverables';out.mkdir(exist_ok=True)
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:864];times=np.array([q['timestamp']for q in B]);vr=np.array([[q[k]for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh')]+[q['peak_excursion']]for q in B]);C0=np.array([q['action']['continuous_action']for q in B],np.float32);D0=np.array([q['action']['discrete_action']for q in B],np.uint8);Bmean=vr[:,0].mean();prev=np.load(r/'all_trajectories.npz',allow_pickle=False);prevLoss=prev['loss_components'][:,:,0].mean(1);prevId=prev['ids'];pbest=prev['loss_components'][np.argmin(prevLoss)];prevCsv=list(csv.DictReader(open(r/'all_trajectories.csv')))
m=json.load(open(root/'delayed/meta.json'));result=[];failed=[]
for p in sorted(r.glob('round2*/*/summary.json')):
 try:s=json.load(p.open())
 except:continue
 if s.get('steps')==1152 and s.get('status')=='complete':continue
 if s.get('steps')!=864 or s.get('status')!='complete':failed.append(dict(path=str(p.parent.relative_to(r)),status=s.get('status'),steps=s.get('steps')));continue
 trace=[json.loads(l)for l in (p.parent/'trace.jsonl').open()];assert len(trace)==864 and all(q['timestamp']==b['timestamp']for q,b in zip(trace,B)),p
 C=np.array([q['action']['continuous_action']for q in trace],np.float32);D=np.array([q['action']['discrete_action']for q in trace],np.uint8);L=np.array([[q[k]for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh','peak_K')]for q in trace],np.float64);assert C.shape==(864,71) and D.shape==(864,4) and np.isfinite(C).all() and (abs(C)<=1.000001).all() and np.isin(D,[0,1]).all();assert abs(L[:,0].mean()-s['mean_loss'])<1e-10
 batch=p.parent.parent.name;id=p.parent.name;z=s.get('params',s.get('config',{}));mode=z.get('plan_mode','unknown');regime={'score_inferred':'Score-inferred hindsight','oracle':'Occupancy oracle','public':'Public-log / equivalent service'}.get(mode,mode);family=batch.split('_')[1];family={'joint':'Joint ROM gradient','fft':'Direct thermal-power FFT','equiv':'Equivalent-service menu','open':'Opening schedules','sched':'Schedule crossover','pulse':'Staggered duty cycles','replace':'Room/AHU substitutions','pressure':'Exact pressure substitution','relax':'Relaxed duty and rounding','roomfirst':'Room-first candidate menu','crossover':'Measured-block crossover','restart':'Multistart joint optimization','milp':'Mixed-integer physical plan','eliminate':'Room-first minimal pressure','final':'Final refinements','local':'Same-state local menu','pareto':'Comfort/energy tradeoff','cont':'Binary continuation','duty':'Rounded fractional duty','recovery':'One-step recovery diagnostic','cont':'Binary continuation','duty':'Rounded fractional duty','recovery':'One-step recovery diagnostic'}.get(family,family);sha=hashlib.sha256(C.tobytes()+D.tobytes()).hexdigest()
 result.append(dict(id=id,path=str(p.parent.relative_to(r)),family=family,information=regime,loss=float(L[:,0].mean()),energy=float(L[:,1].mean()),carbon=float(L[:,2].mean()),comfort=float(L[:,3].mean()),fan_kWh=float(L[:,4].sum()),chiller_kWh=float(L[:,5].sum()),peak_K=float(L[:,6].max()),changed_callbacks=int(np.count_nonzero(np.any(C!=C0,axis=1)|np.any(D!=D0,axis=1))),sha=sha,_C=C,_D=D,_L=L))
result.sort(key=lambda q:q['loss']);assert result;best=result[0];V=np.stack([q['_L']for q in result]);A=np.stack([q['_C']for q in result]);D=np.stack([q['_D']for q in result]);ids=np.array([q['path']for q in result]);loss=V[:,:,0].mean(1)

def public(q):return {k:v for k,v in q.items()if not k.startswith('_')}
def stats(x):
 return dict(runs=len(x),min=float(np.min(x)),p10=float(np.quantile(x,.1)),median=float(np.median(x)),p90=float(np.quantile(x,.9)),max=float(np.max(x)),better_V81=int(np.sum(x<Bmean)),at_target=int(np.sum(x<=.005)))
uniq={}
for q in prevCsv:uniq.setdefault(q['sha'],[]).append(float(q['loss']))
for q in result:uniq.setdefault(q['sha'],[]).append(q['loss'])
uni=np.array([np.median(x)for x in uniq.values()]);r2u={}
for q in result:r2u.setdefault(q['sha'],[]).append(q['loss'])
res={'V81':float(Bmean),'round1':stats(prevLoss),'round2':stats(loss),'round2_unique':stats(np.array([np.median(v)for v in r2u.values()])),'combined_unique':stats(uni),'combined_raw':stats(np.r_[prevLoss,loss]),'best':public(best),'regimes':{},'families':{},'failed_or_partial':failed}
for key,target in [('family','families'),('information','regimes')]:
 for name in sorted(set(q[key]for q in result)):
  rr=[q for q in result if q[key]==name];v=stats(np.array([q['loss']for q in rr]));v['best']=public(min(rr,key=lambda q:q['loss']));res[target][name]=v
res['round2_vs_V81_pct']=100*(best['loss']/Bmean-1);res['target_gap']=best['loss']-.005;res['gap_closed']=float((Bmean-best['loss'])/(Bmean-.005))
(out/'distribution.json').write_text(json.dumps(res,indent=2));
with (out/'round2_trajectories.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(public(best)));w.writeheader();w.writerows(public(q)for q in result)
np.savez_compressed(out/'round2_trajectories.npz',ids=ids,continuous_action=A,discrete_action=D,loss_components=V,loss_component_names=np.array(['total','energy','carbon','comfort','fan_kWh','chiller_kWh','peak_K']),timestamps=times,reference_continuous_action=C0,reference_discrete_action=D0)
# Best score-inferred arm separately from retrospective occupancy oracle.
score=min([q for q in result if q['information']=='Score-inferred hindsight'],key=lambda x:x['loss']);oracle=min([q for q in result if q['information']=='Occupancy oracle'],key=lambda x:x['loss']);select={'best':best,'score_inferred':score,'oracle':oracle}
for label,q in select.items():
 trace=[json.loads(l)for l in (r/q['path']/'trace.jsonl').open()];np.savez_compressed(out/(label+'_readings.npz'),public_obs=np.array([x['public_obs']for x in trace],np.float32),room_temp=np.array([x['room_temp']for x in trace],np.float32),observation_field_names=np.array(m['observation_field_names']),continuous_action=q['_C'],discrete_action=q['_D'],loss_components=q['_L'],timestamps=times)
# Matched ablations and historical baseline.
byid={q['id']:q for q in result};abl={k:byid[k] for k in sorted(byid)if k.startswith('round2_replace_')or k.startswith('round2_pressure_room_')or k.startswith('round2_eliminate_')};(out/'room_ahu_substitution.json').write_text(json.dumps({k:public(v)for k,v in abl.items()},indent=2))
hist=list(csv.DictReader(open(root/'value_pilot/astra_vs_v76_step_losses_0000_4108.csv')))[:864];assert [q['scored_timestamp']for q in hist]==times.tolist();cmp={'V76':np.array([float(q['v76_total_loss'])for q in hist]),'Astra Experiment 1':np.array([float(q['astra_total_loss'])for q in hist]),'V81':vr[:,0],'Round1 best':pbest[:,0],'Round2 best':best['_L'][:,0],'Round2 score-inferred':score['_L'][:,0],'Round2 oracle':oracle['_L'][:,0]}
with (out/'matched_controller_loss.csv').open('w',newline='')as f:w=csv.writer(f);w.writerow(['scored_timestamp',*cmp]);w.writerows(zip(times,*cmp.values()))
with (out/'three_day_comparison.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['controller','day1','day2','day3','all72h']);w.writerows([k,*v.reshape(3,288).mean(1),float(v.mean())]for k,v in cmp.items())
# Named native actuator values for exact reference and best per interval.
full_names=['']*71;norm_names=['']*71
for g in range(3):
 for off,field in enumerate(['supply_air_temperature_setpoint','supply_air_static_pressure_setpoint','recirculation_percentage_command']):full_names[3*g+off]=norm_names[3*g+off]=f'ahu_{g+1}_'+field
for k,field in [(9,'supply_water_temperature_setpoint'),(10,'differential_pressure_setpoint')]:full_names[k]=norm_names[k]=field
for zone,fields in m['zone_action_indices'].items():
 for field,k in fields.items():full_names[k]=zone+'_'+field;norm_names[k]=field
assert all(full_names) and len(set(full_names))==71
binary=['ahu_1_run','ahu_2_run','ahu_3_run','hot_water_plant_run'];spec=[m['action_normalization_metadata'][k]for k in norm_names];lo=np.array([q['min_native_value']for q in spec]);hi=np.array([q['max_native_value']for q in spec]);decode=lambda v:lo+(v+1)*(hi-lo)/2
ref_native=decode(C0);new_native=decode(best['_C']);
with (out/'best_step_commands.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['step','scored_timestamp','V81_total','optimized_total','V81_energy','optimized_energy','V81_carbon','optimized_carbon','V81_discomfort','optimized_discomfort']+['V81_'+k for k in full_names+binary]+['optimized_'+k for k in full_names+binary]);
 for k in range(864):w.writerow([k,times[k],vr[k,0],best['_L'][k,0],vr[k,1],best['_L'][k,1],vr[k,2],best['_L'][k,2],vr[k,3],best['_L'][k,3],*ref_native[k],*D0[k],*new_native[k],*best['_D'][k]])
# Summary charts and exact physical model validation.
phys=json.load(open(r/'round2_phys_rom_receipt.json'));valid=json.load(open(r/'round2_rom_validation.json'));phys['median_best_anchored_error_K']=float(np.median([q['physical_mae']for q in valid if q['ref']=='best']));phys['median_learned_error_K']=float(np.median([q['learned_mae']for q in valid if q['ref']=='best']));pv=json.load(open(r/'round2_proxy_validation.json'));phys['median_proxy_loss_absolute_error']=float(np.median([abs(q['predicted']-q['actual'])for q in pv]));phys['max_proxy_loss_absolute_error']=float(max(abs(q['predicted']-q['actual'])for q in pv));phys['median_proxy_replay_seconds']=float(np.median([q['seconds']for q in pv]));(out/'thermal_model_validation.json').write_text(json.dumps(phys,indent=2))
# Tail experiments remain separate from first-864 target.
tails=[]
for folder in [r/'adaptive_tail_trials',*r.glob('round2_tail*'),*r.glob('round2_fourday*_trials')]:
 if not folder.is_dir():continue
 for q in folder.glob('*/summary.json'):
  s=json.load(q.open());
  if s.get('status')!='complete' or s.get('steps')!=1152:continue
  rows=[json.loads(l)for l in (q.parent/'trace.jsonl').open()];ls=np.array([t['total']for t in rows]);tails.append(dict(id=q.parent.name,first_864=float(ls[:864].mean()),next_288=float(ls[864:].mean()),full_1152=float(ls.mean())))
# True V81 96-hour historical path is separate from identical feedback tail.
vr4=np.array([json.loads(l)['total']for l in open(root/'delayed/results/baseline.jsonl')][:1152]);tails.insert(0,dict(id='V81_original_historical',first_864=float(vr4[:864].mean()),next_288=float(vr4[864:].mean()),full_1152=float(vr4.mean())))
(out/'tail_comparison.json').write_text(json.dumps(tails,indent=2))
full4=[q for q in tails if q['id'].startswith('round2_fourday') and q['id']!='round2_fourday_mix']; best4=min(full4,key=lambda x:x['full_1152'])if full4 else None; near4=[q for q in full4 if q['first_864']<=best['loss']+.00003]; best4near=min(near4,key=lambda x:x['full_1152'])if near4 else None

recovery=[]
for q in sorted(byid):
 if not q.startswith('round2_recovery_example_'):continue
 x=byid[q]; t=290; vv=x['_L'];
 for length in (1,6,12,36,144,864-t):
  k=min(864,t+length);recovery.append(dict(id=q,steps=k-t,reference_loss=float(vr[t:k,0].sum()),adjusted_loss=float(vv[t:k,0].sum()),delta_loss=float((vv[t:k,0]-vr[t:k,0]).sum()),reference_kWh=float(vr[t:k,4:6].sum()),adjusted_kWh=float(vv[t:k,4:6].sum()),reference_discomfort=float(vr[t:k,3].sum()),adjusted_discomfort=float(vv[t:k,3].sum())))
(out/'same_state_recovery_examples.json').write_text(json.dumps(recovery,indent=2))

# Offline hypotheses only; never confuse their objective with real results.
proxy_runs=[]
for f in r.glob('round2*_proxy.json'):
 try:v=json.load(f.open())
 except:continue
 for q in v:
  if isinstance(q,dict) and 'proxy_loss' in q:proxy_runs.append(dict(family=f.stem,**q))
(out/'legal_proxy_proposals.json').write_text(json.dumps(proxy_runs,indent=2))
proxy_big=[]
for f in list(r.glob('round2_crossover_*_plans.json.receipt.json'))+list(r.glob('round2_local_*_plans.json.receipt.json')):
 for q in json.load(open(f)):proxy_big.append(dict(id=q['id'],full_proxy_replays=q.get('trials',0),accepted_mutations=len(q.get('events',[])),proxy_loss=q.get('proxy_loss')))
(out/'proxy_search_counts.json').write_text(json.dumps(proxy_big,indent=2))
roommenu=[]
for f in r.glob('round2_roomfirst_all_plans.json.receipt.json'):
 for q in json.load(open(f)):roommenu.append(dict(id=q['id'],candidate_combinations=q['candidate_combinations'],proxy_loss=q['proxy_loss']))
(out/'roomfirst_menu_counts.json').write_text(json.dumps(roommenu,indent=2))
if (r/'round2_room_examples.json').exists():(out/'same_state_room_examples.json').write_text((r/'round2_room_examples.json').read_text())
diag=[]
for f in r.glob('round2_floor_diag*receipt.json'):
 diag+=json.load(open(f))
(out/'hypothetical_ventilation_relaxation.json').write_text(json.dumps(diag,indent=2))
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(2,2,figsize=(16,9),layout='constrained');fig.patch.set_facecolor('#f8fafc');fig.suptitle('Singapore 7 | Round 2 — measured command-trajectory research',fontsize=20,fontweight='bold',color='#0f172a')
p0=ax[0,0];
for x,name,color in [(prevLoss,'Round 1','#94a3b8'),(loss,'Round 2','#167d9a')]:
 x=np.sort(x);p0.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=name,color=color,lw=2)
p0.axvline(.005,color='#dc2626',ls='--',label='Target');p0.axvline(Bmean,color='#64748b',ls=':');p0.set_xlim(.00495,.0075);p0.set_xlabel('Mean loss (zoom; right tail beyond chart)');p0.set_ylabel('Fraction of measured trials');p0.set_title('A   Distribution by research round',loc='left',fontweight='bold');p0.grid(alpha=.2);p0.legend(fontsize=9)
p1=ax[0,1];t=np.arange(864)/12;p1.plot(t,np.cumsum(vr[:,0]),color='#64748b',label='V81',lw=2);p1.plot(t,np.cumsum(pbest[:,0]),color='#94a3b8',label='Round1 best',lw=2);p1.plot(t,np.cumsum(best['_L'][:,0]),color='#059669',label='Round2 best',lw=2);p1.set_title('B   Cumulative measured loss',loc='left',fontweight='bold');p1.set_xlabel('Hours since Sunday 06:00');p1.set_ylabel('Sum interval loss');p1.legend(fontsize=9);p1.grid(alpha=.2)
p2=ax[1,0];ablabels=['V81'];abvalues=[vr[:,1:4].mean(0)]
for key,label in [('round2_replace_v81_ahu_only','AHU only'),('round2_replace_v81_room_only','Room only'),('round2_replace_v81_joint','Joint')]:
 if key in abl:ablabels.append(label);abvalues.append(abl[key]['_L'][:,1:4].mean(0))
ablabels.append('Best');abvalues.append(best['_L'][:,1:4].mean(0));ar=np.array(abvalues);bottom=np.zeros(len(ar))
for k,col in enumerate(['#64748b','#38bdf8','#f59e0b']):p2.bar(ablabels,ar[:,k],bottom=bottom,label=['Energy','Carbon','Discomfort'][k],color=col);bottom+=ar[:,k]
p2.axhline(.005,color='#dc2626',ls='--');p2.set_title('C   Room-only vs AHU-only command ablation',loc='left',fontweight='bold');p2.set_ylabel('Mean interval loss');p2.legend(fontsize=9)
p3=ax[1,1];fam=sorted(res['families'],key=lambda k:res['families'][k]['median']);fdata=[[q['loss']for q in result if q['family']==k]for k in fam];p3.boxplot(fdata,vert=False,tick_labels=fam,showfliers=False);p3.axvline(.005,color='#dc2626',ls='--');p3.axvline(Bmean,color='#64748b',ls=':');p3.set_xlim(.00495,min(.012,max([np.quantile(x,.9)for x in fdata])*1.05));p3.set_xlabel('Mean loss (tails may be clipped)');p3.set_title('D   Results by command-combination family',loc='left',fontweight='bold');p3.tick_params(axis='y',labelsize=9)
for aa in ax.flat:aa.set_facecolor('white')
fig.savefig(out/'round2_trajectory_distribution_16x9.png',dpi=150);plt.close(fig)
# Recovery / state carryover figure, separate from 72-hour candidate rankings.
fig,ax=plt.subplots(2,2,figsize=(16,9),layout='constrained');fig.patch.set_facecolor('#f8fafc');fig.suptitle('Singapore 7 | Future recovery and hardware constraints',fontsize=20,fontweight='bold',color='#0f172a')
p0=ax[0,0]; sel=[('V81 original','V81_original_historical'),('Common feedback\nV81 prefix','adaptive_tail_baseline'),('Common feedback\noptimized prefix','round2_tail_latest_best'),('Four-day optimized','round2_fourday_baseline'),('Frozen prefix +\noptimized day 4','round2_fourday_mix_tailonly')];lab=[];vv=[]
for label,id in sel:
 q=next((x for x in tails if x['id']==id),None)
 if q:lab.append(label);vv.append([q['first_864'],q['next_288']])
vv=np.array(vv);k=np.arange(len(lab));p0.bar(k-.18,vv[:,0],width=.36,color='#167d9a',label='First 72 hours');p0.bar(k+.18,vv[:,1],width=.36,color='#f59e0b',label='Day 4');p0.set_xticks(k,lab,fontsize=8);p0.set_ylabel('Mean interval loss');p0.set_title('A   Same prefix vs future recovery',loc='left',fontweight='bold');p0.legend(fontsize=9);p0.grid(axis='y',alpha=.2)
p1=ax[0,1];opt=[x for x in tails if x['id'].startswith('round2_fourday')];base=[x for x in tails if x['id']=='V81_original_historical'];common=[x for x in tails if 'tail' in x['id']];
for group,label,col in [(opt,'Full-horizon / hybrid optimization','#059669'),(base,'V81 historical','#64748b'),(common,'Same-feedback continuations','#f59e0b')]:
 if group:p1.scatter([x['first_864']for x in group],[x['next_288']for x in group],s=45,color=col,label=label,alpha=.85)
 p1.axvline(.005,color='#dc2626',ls='--',alpha=.7)
p1.set_xlabel('First 72-hour mean loss');p1.set_ylabel('Day-four mean loss');p1.set_title('B   Measured 72h–96h tradeoff',loc='left',fontweight='bold');p1.legend(fontsize=8);p1.grid(alpha=.2)
p2=ax[1,0];
for key,label,col in [('round2_recovery_example_room_only','Room-only substitution','#167d9a'),('round2_recovery_example_joint','Warmer SAT + room dampers','#059669')]:
 if key in byid:
  x=byid[key]['_L'];k=np.arange(36)*5+5;p2.plot(k,np.cumsum(x[290:326,0]-vr[290:326,0]),label=label,color=col,lw=2)
p2.axhline(0,color='#64748b',ls=':');p2.set_xlabel('Elapsed minutes from changed command');p2.set_ylabel('Cumulative loss delta vs fixed V81');p2.set_title('C   Immediate saving reverses with later state',loc='left',fontweight='bold');p2.legend(fontsize=9);p2.grid(alpha=.2)
p3=ax[1,1];
if diag:
 ddg=sorted([(q['settings'].get('diagnostic_min_damper',.1)*100,q['proxy_energy']+q['proxy_discomfort']+.0000167)for q in diag]);p3.plot([q[0]for q in ddg],[q[1]for q in ddg],marker='o',color='#167d9a',lw=2,label='Hypothetical ROM only');p3.scatter([10],[best['loss']],marker='D',color='#059669',s=65,label='Best legal measured');p3.axhline(.005,color='#dc2626',ls='--',label='Target');p3.set_xlabel('Hypothetical minimum damper opening (%)');p3.set_ylabel('Estimated mean loss');p3.set_title('D   Hardware floor diagnostic (not legal changes)',loc='left',fontweight='bold');p3.legend(fontsize=9);p3.grid(alpha=.2)
for aa in ax.flat:aa.set_facecolor('white')
fig.savefig(out/'round2_recovery_tradeoffs_16x9.png',dpi=150);plt.close(fig)

# Report. Measured numbers only as actual performance.
lines=['# Singapore 7 — second 60-minute retrospective trajectory search','',f'**Best measured mean loss: {best["loss"]:.9f}** (V81 {Bmean:.9f}; previous best {prevLoss.min():.9f}; target 0.005). Improvement vs V81 {100*(1-best["loss"]/Bmean):.2f}%; {100*res["gap_closed"]:.1f}% of initial gap closed.','',f'Round 2: {len(result)} full measured runs ({len(r2u)} distinct command vectors). Both rounds: {len(uni)} distinct measured command vectors; {res["combined_unique"]["at_target"]} meet 0.005. Failed and partial runs are separated.','', '## Scope and method','Singapore 7, building_train_8, fixed seed 184271, first 864 consecutive five-minute steps from 2023-10-15 06:00. Additional CPU VM budget authorized 17:27:17 UTC through 18:27:17 UTC on 2026-12-30, nine logical CPUs, at most eight simultaneous jobs. No changes to GitHub or submission files.',f'Physical sparse solver compressed from {phys["nodes"]:,} thermal nodes to {phys["rank"]} states. Exact zero-lag room heat response error {phys["exact_G0_error"]:.3g} K/kW. On previously measured paths, median best-anchor reconstruction error {phys["median_best_anchored_error_K"]:.6g} K versus learned model {phys["median_learned_error_K"]:.6g} K. We use actual public scenario physics and time-aligned future logs retrospectively. The score-inferred variants use offline aggregate evaluator feedback; oracle variants use hidden occupancy labels. Neither is a competition-ready causal controller. All leading candidates were replayed on the original simulator.','', '## Measured comparisons','| Controller | Mean loss |','|---|---:|']
for k,v in cmp.items():lines.append(f'| {k} | {v.mean():.9f} |')
lines+=['','## Actual room/AHU substitution tests','| Experiment | Loss | Discomfort | Peak K |','|---|---:|---:|---:|']
for k,q in abl.items():lines.append(f'| {k.removeprefix("round2_")} | {q["loss"]:.9f} | {q["comfort"]:.9g} | {q["peak_K"]:.4f} |')
lines+=['','## Surrogate search (separate from actual simulator runs)',f'{len(proxy_runs)} legal command plans ranked by full ROM proxy, {sum(q["full_proxy_replays"]for q in proxy_big)} full proxy trial evaluations in crossover/local search, and {sum(q["candidate_combinations"]for q in roommenu)} local room/AHU macro candidate evaluations. These are not added to actual measured trajectory counts.','', '## Family distribution','| Family | Runs | Best | Median |','|---|---:|---:|---:|']
for k,q in sorted(res['families'].items(),key=lambda x:x[1]['min']):lines.append(f'| {k} | {q["runs"]} | {q["min"]:.9f} | {q["median"]:.9f} |')
lines+=['', '## Best trajectory details',f'{best["changed_callbacks"]} of 864 commands changed relative to V81; fan {vr[:,4].sum():.2f} → {best["fan_kWh"]:.2f} kWh; chiller {vr[:,5].sum():.2f} → {best["chiller_kWh"]:.2f} kWh; discomfort {vr[:,3].mean():.9f} → {best["comfort"]:.9f}; peak {vr[:,6].max():.4f} → {best["peak_K"]:.4f} K.','', '## Next-day and four-day tests (separate from first-864 target)' , 'Adaptive-tail tests use the same public feedback law after the optimized prefix; four-day trials optimize the whole horizon retrospectively. Neither is a claim of actual V81 adaptive continuation.']
for x in tails:lines.append(f'- {x["id"]}: first864 {x["first_864"]:.8f}; next288 {x["next_288"]:.8f}; full1152 {x["full_1152"]:.8f}.')
if best4:lines.append(f'Best four-day measured plan: {best4["id"]}, mean {best4["full_1152"]:.9f}; original V81 historical four-day loss {vr4.mean():.9f}.')
if best4near:lines.append(f'Best measured four-day plan within 0.000030 of the 72-hour optimum: {best4near["id"]}; first72 {best4near["first_864"]:.9f}, day4 {best4near["next_288"]:.9f}.')

lines+=['','## Same-state recovery example (fixed subsequent V81 commands)','The one-step substitution was applied at interval ending Monday 06:15. Cumulative actual loss differences over subsequent intervals quantify delayed recovery; this fixed-command control is not adaptive V81.']
for q in recovery:lines.append(f'- {q["id"]}, {q["steps"]} intervals: loss difference {q["delta_loss"]:+.8f}; energy {q["reference_kWh"]:.4f} → {q["adjusted_kWh"]:.4f} kWh.')
lines+=['','## Hypothetical ventilation relaxation (not legal commands or simulator scores)','These diagnostic results vary the imposed room airflow floor in the surrogate only. They are NOT actual controller scores or a proposal to bypass legal equipment constraints.']
for x in diag:lines.append(f'- floor {x["settings"].get("diagnostic_min_damper")}: proxy energy {x["proxy_energy"]:.8f}, comfort {x["proxy_discomfort"]:.8f}, max flow constraint violation {x["flow_violation"]:.6f}.')
lines+=['','## Reproducibility','round2_trajectories.npz stores each completed actual normalized command and seven measured loss/energy/peak columns; ids align with CSV. The command CSV decodes exact named actuator settings for V81 and the best run. Physical room readings archives preserve the delayed decision-time public observations and physical end-of-step room temperatures; hidden occupancy not included in public-reading exports. The previous round artifacts remain unchanged in Library. No repository changes or submission.']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:res[k]for k in ['V81','round1','round2','combined_unique','best','target_gap','gap_closed']},indent=2),flush=True)
