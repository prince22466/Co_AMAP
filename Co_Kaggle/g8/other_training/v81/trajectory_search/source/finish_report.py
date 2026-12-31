import json,csv,hashlib,zipfile,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).parent.resolve(); root=r.parent
D=json.load(open(r/'distribution.json')); z=np.load(r/'all_trajectories.npz',allow_pickle=False); metadata=json.load(open(root/'delayed/meta.json'))
rows=list(csv.DictReader(open(r/'all_trajectories.csv'))); best=D['best']; B=D['reference_loss']; goal=D['target']; A=z['continuous_action']; S=z['discrete_action']; V=z['loss_components']; C=z['reference_continuous_action']; R=z['reference_discrete_action']; ids=z['ids']; timestamps=z['timestamps']; ref=np.load(r/'reference_readings.npz',allow_pickle=False)['loss_components']
i=int(np.where(ids==best['batch']+'/'+best['id'])[0][0]); assert i==0
sc=D.get('score-inferred hindsight_best'); oracle=D.get('hindsight occupancy oracle_best'); oi=int(np.where(ids==oracle['batch']+'/'+oracle['id'])[0][0]) if oracle else i; idx=int(np.where(ids==sc['batch']+'/'+sc['id'])[0][0]) if sc else i
roomnames=sorted(metadata['zone_action_indices']); damper=np.array([metadata['zone_action_indices'][k]['supply_air_damper_percentage_command']for k in roomnames]); reheat=np.array([metadata['zone_action_indices'][k]['reheat_valve_percentage_command']for k in roomnames]);
analysis={}
for label,j in [('best',i),('score_inferred',idx)]:
 c=A[j]; d=S[j]; b=V[j]; mask=R[:,:3].astype(bool); m2=d[:,:3].astype(bool)
 out={ 'id':str(ids[j]), 'changed_steps':int(np.count_nonzero(np.any(c!=C,axis=1)|np.any(d!=R,axis=1))), 'AHU_on_intervals_reference':R[:,:3].sum(0).tolist(),'AHU_on_intervals_new':d[:,:3].sum(0).tolist(),'AHU_mean_SAT_K_reference':[float((295+10*C[:,k])[mask[:,g]].mean()) for g,k in enumerate([0,3,6])],'AHU_mean_SAT_K_new':[float((295+10*c[:,k])[m2[:,g]].mean()) for g,k in enumerate([0,3,6])],'mean_room_damper_pct_reference':float((50+50*C[:,damper]).mean()),'mean_room_damper_pct_new':float((50+50*c[:,damper]).mean()),'components_reference':ref[:,:4].mean(0).tolist(),'components_new':b[:,:4].mean(0).tolist(),'fan_kWh_reference':float(ref[:,4].sum()),'fan_kWh_new':float(b[:,4].sum()),'chiller_kWh_reference':float(ref[:,5].sum()),'chiller_kWh_new':float(b[:,5].sum()),'peak_K_reference':float(ref[:,6].max()),'peak_K_new':float(b[:,6].max())}
 out['three_24h_blocks']=[{'start':str(timestamps[k]),'end':str(timestamps[k+287]),'reference':float(ref[k:k+288,0].mean()),'new':float(b[k:k+288,0].mean())}for k in (0,288,576)]
 analysis[label]=out
(r/'command_analysis.json').write_text(json.dumps(analysis,indent=2))
hist=list(csv.DictReader(open(root/'value_pilot/astra_vs_v76_step_losses_0000_4108.csv')))[:864]
assert [q['scored_timestamp']for q in hist]==timestamps.tolist()
compare={'V81':ref[:,0],'V76':np.array([float(q['v76_total_loss'])for q in hist]),'Astra Experiment_1':np.array([float(q['astra_total_loss'])for q in hist]),'Best measured':V[i,:,0],'Best occupancy oracle':V[oi,:,0],'Best score-inferred':V[idx,:,0]}
with (r/'matched_controller_comparison.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['scored_timestamp',*compare]);w.writerows(zip(timestamps,*compare.values()))
compare_mean={k:float(v.mean())for k,v in compare.items()}
# Human-readable, exact per-step normalized action comparison and named native values.
full_names=['']*71; norm_names=['']*71
for g in range(3):
 for off,field in enumerate(['supply_air_temperature_setpoint','supply_air_static_pressure_setpoint','recirculation_percentage_command']):
  full_names[3*g+off]=norm_names[3*g+off]=f'ahu_{g+1}_'+field
for k,field in [(9,'supply_water_temperature_setpoint'),(10,'differential_pressure_setpoint')]:full_names[k]=norm_names[k]=field
for zone,fields in metadata['zone_action_indices'].items():
 for field,k in fields.items():full_names[k]=zone+'_'+field;norm_names[k]=field
assert all(full_names) and len(set(full_names))==71
binary=['ahu_1_run','ahu_2_run','ahu_3_run','hot_water_plant_run']
def decode(v):
 specs=[metadata['action_normalization_metadata'][k]for k in norm_names]; lo=np.array([q['min_native_value']for q in specs]); hi=np.array([q['max_native_value']for q in specs]); return lo+(v+1)*(hi-lo)/2
ref_native=decode(C); best_native=decode(A[i]);
with (r/'best_step_commands.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['step','scored_timestamp','V81_total','optimized_total','V81_energy','optimized_energy','V81_carbon','optimized_carbon','V81_discomfort','optimized_discomfort']+['V81_'+k for k in full_names+binary]+['optimized_'+k for k in full_names+binary]);
 for k in range(864):w.writerow([k,timestamps[k],ref[k,0],V[i,k,0],ref[k,1],V[i,k,1],ref[k,2],V[i,k,2],ref[k,3],V[i,k,3],*ref_native[k],*R[k],*best_native[k],*S[i,k]])


# Tail replay: distinguish adaptive public feedback from fixed original commands.
tails=[]
for folder,mode in [('tail_trials','fixed original commands'),('adaptive_tail_trials','same adaptive public feedback')]:
 for p in sorted((r/folder).glob('*/summary.json')):
  s=json.load(open(p))
  if s.get('status')!='complete' or s.get('steps')!=1152:continue
  t=np.array([[x[k]for k in ('total','energy','carbon','comfort','peak_K')]for x in map(json.loads,(p.parent/'trace.jsonl').open())]);tails.append(dict(id=p.parent.name,mode=mode,first_864=float(t[:864,0].mean()),next_288=float(t[864:,0].mean()),full_1152=float(t[:,0].mean()),tail_comfort=float(t[864:,3].mean()),tail_peak=float(t[864:,4].max())))
(r/'tail_comparison.json').write_text(json.dumps(tails,indent=2))
# Chart uses one measured loss per unique command trajectory; zoomed ECDF and full tail on log axis.
vals=np.array([float(x['loss'])for x in rows]); unique={}
for x in rows:unique.setdefault(x['sha'],[]).append(float(x['loss']))
u=np.sort([np.median(v)for v in unique.values()]); t=np.arange(864)/12
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569'})
fig,axs=plt.subplots(2,2,figsize=(16,9),layout='constrained');fig.patch.set_facecolor('#f8fafc');fig.suptitle('Singapore 7 | First 72 hours: retrospective trajectory search',fontsize=20,fontweight='bold',color='#0f172a')
a=axs[0,0];a.step(u,np.arange(1,len(u)+1)/len(u),where='post',color='#167d9a',lw=2);a.axvline(goal,color='#dc2626',ls='--',label='Target 0.005');a.axvline(B,color='#64748b',ls='--',label='V81');a.axvline(best['loss'],color='#059669',ls=':',label=f"Best {best['loss']:.6f}");a.set_xscale('log');a.set_xlabel('Mean loss (log scale)');a.set_ylabel('Fraction of trajectories');a.set_title(f"A   Measured loss distribution ({len(u)} unique commands)",loc='left',fontweight='bold');a.legend(fontsize=9);a.grid(alpha=.2)
a=axs[0,1];a.plot(t,np.cumsum(ref[:,0]),label='V81',color='#64748b',lw=2);a.plot(t,np.cumsum(V[oi,:,0]),label='Best occupancy oracle',color='#059669',lw=2);a.plot(t,np.cumsum(V[idx,:,0]),label='Score-inferred hindsight',color='#167d9a',ls='--');a.set_title('B   Cumulative measured loss',loc='left',fontweight='bold');a.set_xlabel('Simulated hours since Sunday 06:00');a.set_ylabel('Sum of interval losses');a.grid(alpha=.2);a.legend(fontsize=9)
a=axs[1,0];labels=['V81','Occupancy oracle','Score-inferred']; v=np.array([ref[:,1:4].mean(0),V[oi,:,1:4].mean(0),V[idx,:,1:4].mean(0)]); bottom=np.zeros(3)
for k,col in enumerate(['#64748b','#38bdf8','#f59e0b']):a.bar(labels,v[:,k],bottom=bottom,label=['Energy','Carbon','Discomfort'][k],color=col);bottom+=v[:,k]
a.axhline(goal,color='#dc2626',ls='--');a.set_ylim(0, B*1.14);a.set_title('C   Loss components',loc='left',fontweight='bold');a.legend(fontsize=9);a.set_ylabel('Mean interval loss')
a=axs[1,1]; delta=50*(A[idx][:,damper]-C[:,damper]);im=a.imshow(delta.T,aspect='auto',origin='lower',extent=(0,72,0,30),vmin=-25,vmax=25,cmap='RdBu_r');a.set_title('D   Room damper command change vs V81',loc='left',fontweight='bold');a.set_xlabel('Simulated hours');a.set_ylabel('Room index (lexicographic)');fig.colorbar(im,ax=a,label='Percentage points');
for a in axs.flat:a.set_facecolor('white')
fig.savefig(r/'trajectory_distribution_16x9.png',dpi=150,bbox_inches=None);plt.close(fig)
# Text synopsis uses full precision internally. No claim of online validity.
b=analysis['best']; s=analysis['score_inferred']; lines=['# Singapore 7 — 72-hour retrospective command trajectory research','',f'**Best measured mean loss: {best["loss"]:.9f}** (target 0.005; {100*(best["loss"]/goal-1):.2f}% above target). V81 baseline {B:.9f}; improvement {100*(1-best["loss"]/B):.2f}%; {100*D["target_gap"]["fraction_original_gap_closed"]:.1f}% of the original gap closed.','', '## Scope','First 864 five-minute intervals (2023-10-15 06:00 to 2023-10-18 06:00, scored interval end timestamps 06:05–06:00). Singapore7 / building_train_8, seed 184271. Every trajectory was replayed from the same initial physical state; trajectories and actual evaluator loss are aligned by timestamp. Offline retrospective research uses future recorded information, not a submission-ready policy. Oracle arms additionally use true room occupancy; score-inferred arms reconstruct vacancy/occupancy weights from retrospective aggregate discomfort probes, which are also unavailable to live controllers. No repository changes or submission. Source V81 SHA256 3b720c9a1d4ef7c3e105b3dfd0b51f2b3285bdf142a2159094515934233c704e.','', '## Distribution',f'{D["raw"]["runs"]} complete measured trajectories, {D["unique_distribution"]["unique"]} unique command sequences. {D["raw"]["below_V81"]} runs beat V81; {D["raw"]["at_goal"]} reach 0.005. Unique distribution p10 {D["unique_distribution"]["p10"]:.8f}, median {D["unique_distribution"]["median"]:.8f}, p90 {D["unique_distribution"]["p90"]:.8f}. Includes deliberately poor exploratory probes; this is a search distribution, not IID sampling or uncertainty estimates.','', '## Best by information regime','| Regime | Best | Complete runs |','|---|---:|---:|']
for name,x in D['groups']['regime'].items():lines.append(f'| {name} | {x["min"]:.9f} | {x["runs"]} |')
lines += ['', '## Matched historical controllers',*['- '+k+': '+format(v,'.9f') for k,v in compare_mean.items()],'Historical V76 and Astra Experiment_1 traces match all 864 scored timestamps; their exact historical per-step losses are in matched_controller_comparison.csv.','', '## Command changes',f'Best strategy jointly changes room damper openings and AHU supply-air temperature/pressure along an entire 72-hour path, with the run schedule fixed for gradient optimization. Source trajectories are reanchored to measured temperatures and optimized using learned thermal impulse response. New actions are measured by the simulator, not predicted score alone.',f'Best: {b["changed_steps"]} changed complete building command vectors, fan {b["fan_kWh_reference"]:.2f} → {b["fan_kWh_new"]:.2f} kWh; chiller {b["chiller_kWh_reference"]:.2f} → {b["chiller_kWh_new"]:.2f} kWh. Peak occupied excursion {b["peak_K_reference"]:.4f} → {b["peak_K_new"]:.4f} K.',f'Best score-inferred: {s["changed_steps"]} changed vectors. Per-AHU mean commanded SAT, damper changes, daily blocks and loss components in command_analysis.json.','', '## Tail effects','The 72h optimum can leave a different slow thermal state. Reusing the exact V81 command vectors on the following day is an open-loop stress check, not a fair comparison with adaptive V81. The separate common-feedback continuation uses the same public feedback law after the 864-step prefix, not future hidden occupancy.']
for x in tails:lines.append(f'- {x["id"]} ({x["mode"]}): first 864 {x["first_864"]:.8f}; following 288 {x["next_288"]:.8f}; all 1,152 {x["full_1152"]:.8f}.')
lines += ['', '## Interpretation','The target was not reached unless the measured distribution above explicitly counts a qualifying run. Most of the gain comes from using the comfort band more efficiently and reducing unnecessary cooling of low-value/vacant zones. Mere reductions in all dampers, intermittent cycling, and loose LP schedules can greatly increase discomfort or shift recovery to later intervals. A transferable controller should predict thermal response and occupancy with causal readings, optimize the shared AHU and room flows together, and include terminal thermal state and next-opening constraints. Validate using held-out buildings before claiming deployment improvements.','', '## Files','- best_step_commands.csv: exact matched V81/optimized per-step losses and decoded named actuator commands, native units; raw float32 normalized vectors are in NPZ.','- all_trajectories.csv: one measured receipt per full candidate, component means, peak excursion, command SHA256.','- all_trajectories.npz: arrays (trajectory, step, actuator), 71 continuous normalized commands, 4 binary commands, seven measured loss/energy/peak columns; timestamps and reference actions.','- best_readings.npz, best_score_inferred_readings.npz, reference_readings.npz: public decision-time readings (283 per step; native sensor delay retained), measured end-of-step room temperatures, matching command vectors and actual evaluator loss.','- command_analysis.json, hourly_best.csv, daily_best.csv, tail_comparison.json, matched_controller_comparison.csv: diagnostic comparisons.','- trajectory_distribution_16x9.png: distribution, cumulative losses, loss components and room damper changes.','- Code and parameter/evaluation receipts are included for reproducibility. Use the original repository simulator and scenario data; no claim that source archives are a standalone runnable simulator.']
(r/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:17])); print(json.dumps(analysis,indent=2));print(json.dumps(tails,indent=2))
