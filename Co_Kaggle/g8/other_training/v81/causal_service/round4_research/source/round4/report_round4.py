"""Sanitized fourth-round handoff: aggregate measured metrics, matched normalized
commands and loss components only. No raw public readings or room occupancy.
"""
import json,csv,hashlib,zipfile,os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).parent.parent.resolve();root=r.parent.parent;out=r/'round4_results';out.mkdir(exist_ok=True)
keys=('total','energy','carbon','comfort','peak_excursion','fan_kWh','chiller_kWh')
base=[json.loads(l)for l in (root/'delayed/results/baseline.jsonl').open()][:4109];N=len(base);assert N==4109
ts=np.array([v['timestamp']for v in base]);bd=pd.to_datetime(ts);mins=bd.hour*60+bd.minute;phase=np.select([(mins>=300)&(mins<390),(mins>=390)&(mins<960),(mins>=960)&(mins<=1140)],['opening','occupied_core','closing'],default='night')
x0=np.array([[v[k]for k in keys]for v in base],float);rows=[];pref=[];full=[];phase_rows=[];daily=[];receipts={};arrays={'timestamps':ts};holdout=[]
def stats(x):return dict(loss=float(x[:,0].mean()),energy=float(x[:,1].mean()),carbon=float(x[:,2].mean()),comfort=float(x[:,3].mean()),peak_K=float(x[:,4].max()),fan_kWh=float(x[:,5].sum()),chiller_kWh=float(x[:,6].sum()))
def trace(p):return [json.loads(l)for l in p.open()]
guard=trace(r/'round3/flow_conf_4109/trace.jsonl');g0=np.array([[v[k]for k in keys]for v in guard]);
def add(name,z,s,oracle=False):
 t=len(z)
 if not t:return
 assert [v['timestamp']for v in z]==[v['timestamp']for v in base[:t]],name
 assert all(v['room_occ']==b['room_occ']for v,b in zip(z,base)),name
 a=np.array([v['action']['continuous_action']for v in z],np.float32);b=np.array([v['action']['discrete_action']for v in z],np.int8);assert np.isfinite(a).all()and(abs(a)<=1.00001).all()and np.isin(b,[0,1]).all(),name
 x=np.array([[v[k]for k in keys]for v in z],float);assert np.isfinite(x).all()
 d=dict(run=name,steps=t,case=s.get('case','building_train_8/singapore_7'),status=s.get('status','complete'),oracle_diagnostic=oracle,**stats(x),runtime_seconds=s.get('runtime_seconds'),controller_ms=s.get('mean_controller_ms'),notebook_sha=s.get('notebook_sha'))
 d['baseline_loss']=float(x0[:t,0].mean());d['guard_loss']=float(g0[:t,0].mean());d['delta_V81_pct']=100*(d['loss']/d['baseline_loss']-1);d['delta_guard_pct']=100*(d['loss']/d['guard_loss']-1);d['changed_actions']=sum(v['action']!=b0['action']for v,b0 in zip(z,guard));rows.append(d)
 if t>=864:pref.append(dict(run=name,oracle_diagnostic=oracle,steps=864,**stats(x[:864]),delta_guard_pct=100*(x[:864,0].mean()/g0[:864,0].mean()-1)))
 if t==N and d['status']=='complete' and not oracle:
  full.append(d);arrays[name+'_losses']=x;arrays[name+'_continuous']=a;arrays[name+'_discrete']=b
  for ph in np.unique(phase):
   q=phase==ph;phase_rows.append(dict(run=name,phase=ph,steps=int(q.sum()),**stats(x[q])))
  for day in sorted(set(bd.date)):
   q=bd.date==day;daily.append(dict(run=name,date=str(day),steps=int(q.sum()),**stats(x[q])))
add('V81',base,{'status':'complete'});add('V84_guard',guard,json.load(open(r/'round3/flow_conf_4109/summary.json')));add('V84_tier_calibrated',trace(r/'round3/flow_tier_open_4109/trace.jsonl'),json.load(open(r/'round3/flow_tier_open_4109/summary.json')))
for p in sorted((r/'round4').glob('*/summary.json')):
 s=json.load(p.open());name=p.parent.name
 if s.get('status')=='running' or s.get('case')!='building_train_8/singapore_7':continue
 tr=p.parent/'trace.jsonl'
 if not tr.exists():continue
 z=trace(tr)[:s['steps']]
 try:add(name,z,s,'oracle_diagnostic'in s)
 except (AssertionError,KeyError,ValueError) as e:print('invalid',name,e);continue
 receipts[name]=s
for name,data in [('all_trials',rows),('first864',pref),('full_trials',full),('phase',phase_rows),('daily',daily)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
np.savez_compressed(out/'matched_commands_and_losses.npz',**arrays);(out/'receipts.json').write_text(json.dumps(receipts,indent=2))

# Matched independent-building smoke test, if completed (never mix with SG7).
hb=trace(r/'runs/holdout_v81/trace.jsonl');hg=trace(r/'round3/holdout_conf_864/trace.jsonl');hrows=[]
for name,z in [('V81',hb),('V84_guard',hg)]+[(p.parent.name,trace(p.parent/'trace.jsonl'))[:2]for p in sorted((r/'round4').glob('holdout*/summary.json'))if json.load(p.open())['status']=='complete']:
 n=len(z);assert n==len(hb)==864;assert [v['timestamp']for v in z]==[v['timestamp']for v in hb];assert all(v['room_occ']==b['room_occ']for v,b in zip(z,hb));xx=np.array([[v[k]for k in keys]for v in z],float);hrows.append(dict(run=name,steps=n,**stats(xx)))
pd.DataFrame(hrows).to_csv(out/'transfer_singapore6_864.csv',index=False)

# Four-arm paired factorial. Prefixes identical across recovery laws by
# nested fork; effects are summed independently, not simulation trajectory.
four=[]
for p in sorted((r/'round4/fourarm_6').glob('*_native_default.json')):
 q=json.load(p.open());i=q['step'];h=str(max(map(int,q['horizons'])));s={(a,b):json.load(open(p.parent/f'{i}_{a}_{b}.json'))for a,b in [('native','default'),('native','planner'),('cheap','default'),('cheap','planner')]}
 assert s['native','default']['prefix_actions']==s['native','planner']['prefix_actions']and s['cheap','default']['prefix_actions']==s['cheap','planner']['prefix_actions']
 row=dict(step=i,phase=q['phase'],tail_steps=int(h))
 for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh'):
  vals={ab:v['prefix'][k]+v['horizons'][h][k]for ab,v in s.items()};row[f'{k}_cheap_default_delta']=vals['cheap','default']-vals['native','default'];row[f'{k}_native_planner_delta']=vals['native','planner']-vals['native','default'];row[f'{k}_cheap_planner_delta']=vals['cheap','planner']-vals['native','default'];row[f'{k}_interaction']=vals['cheap','planner']-vals['cheap','default']-vals['native','planner']+vals['native','default']
 four.append(row)
pd.DataFrame(four).to_csv(out/'fourarm_factorial.csv',index=False)
bank=[]
for p in sorted((r/'round4/bank_18').glob('*_*.json')):
 q=json.load(p.open())
 if 'variant'not in q:continue
 for h,v in q['horizons'].items():bank.append(dict(step=q['step'],phase=q['phase'],variant=q['variant'],steps=int(h),same=q['same'],**v))
pd.DataFrame(bank).to_csv(out/'branch_bank.csv',index=False)
if bank:
 bb=pd.DataFrame(bank);bb=bb[bb.steps==36];bsummary=bb.groupby('variant').agg(states=('step','count'),wins=('total',lambda x:int((x<0).sum())),summed_delta=('total','sum'),median_delta=('total','median'),worst_delta=('total','max'),mean_comfort=('comfort','mean'));bsummary.to_csv(out/'branch_bank_summary.csv')
openbank=[]
for p in sorted((r/'round4/open_bank_4').glob('*_*.json')):
 q=json.load(p.open())
 if 'variant'not in q:continue
 for h,v in q['horizons'].items():openbank.append(dict(step=q['step'],variant=q['variant'],steps=int(h),changed=q['same'],initial_room_mean_K=q['initial_room_mean_K'],initial_outdoor_mean_K=q['initial_outdoor_mean_K'],**v))
if openbank:pd.DataFrame(openbank).to_csv(out/'opening_branch_bank.csv',index=False)
if openbank:
 ob=pd.DataFrame(openbank);ob=ob[ob.steps==36];ob.groupby('variant').agg(states=('step','count'),wins=('total',lambda x:int((x<0).sum())),summed_delta=('total','sum'),summed_comfort=('comfort','sum'),worst_peak_extra_K=('peak_extra_K','max')).to_csv(out/'opening_branch_bank_summary.csv')
for f in ['CONTROL_FORMULATION.md','TRAJECTORY_GENERATOR.md','holdout_first_report.csv','trajectory_motif_receipt.json','trajectory_motif_v2_receipt.json','trajectory_motif_v3_receipt.json','teacher_diagnostics.log','macro_selector_receipt.json','rom_multiscale_receipt.json','test_recovery_quantile.log','test_lp_thermal.log']:
 p=r/'round4'/f
 if p.exists():(out/f).write_bytes(p.read_bytes())
best=min(full,key=lambda q:q['loss']);causal=min((q for q in full if q['run']!='V84_tier_calibrated' and 'learned' not in q['run'] and 'rom' not in q['run']),key=lambda q:q['loss']);goal=float(x0[:,0].mean())*.92;baseline=float(x0[:,0].mean());guardloss=float(g0[:,0].mean())
lines=['# Round 4 — joint room/AHU allocation and recovery','',f'8% target relative to V81 {baseline:.9f}: **{goal:.9f}**. Best measured complete matched run {best["run"]} **{best["loss"]:.9f}** ({-best["delta_V81_pct"]:.3f}% lower than V81). Confidence-guarded previous winner {guardloss:.9f}. Same-building calibrated models are marked in receipts and do not establish clean transfer.','', f'Best new/guarded non-ROM and non-branch-trained full run: **{causal["run"]} {causal["loss"]:.9f}** ({-causal["delta_V81_pct"]:.3f}% lower than V81; peak {causal["peak_K"]:.3f} K). This remains same development scenario evidence, not an independent competition result.','', '## Physical closed-loop comparisons (Singapore 7, identical 4,109 ticks)','', '|Run|Loss|Energy|Carbon|Discomfort|Peak K|Change vs V81|','|---|---:|---:|---:|---:|---:|---:|']
for q in sorted(full,key=lambda q:q['loss']):lines.append(f'|{q["run"]}|{q["loss"]:.9f}|{q["energy"]:.9f}|{q["carbon"]:.9f}|{q["comfort"]:.9f}|{q["peak_K"]:.3f}|{q["delta_V81_pct"]:+.3f}%|')
lines+=['','## Why broad core-hour changes are hard','The actual previous confidence-guarded ledger has 75.28% weighted energy/carbon in core hours, 8.50% opening, 16.05% closing and 0.17% night. Opening/closing alone would require 22.35% net reduction to meet the target at unchanged discomfort; core only 7.29%. In matched first 864, the native/guard already used min fan pressure and max recirculation 100% of core on intervals, and 285 K supply 99.12%. Most nonfloor core rooms (occupied or not) measured around 296.975 K, very close to the high edge. Legal minimum 10% damper and 200 Pa running pressure and maximum 70% recirculation were preserved; no floor relaxation was used.','', '## Multi-step designs','1. Linear room heat-service optimizer separates thermal cooling q from actual actuator combination. For fixed run/SAT/pressure, temperatures depend affinely on q; linear constraints enforce comfort, damper floor, max flow and shared capacity. Candidate vs fixed native first command uses the same tail menu. Native and ROM core strict LP initially produced zero selected changes. Soft expected person-weighted loss was tested separately.', '2. Opening planner controls each room at each forecast step and optimizes delay/pressure through post-opening recovery. Variants with full-building ROM, economizer stages or expanded metadata-legal pressure are explicitly experimental. No new heating service is permitted.', '3. Economic allocation minimizes candidate physical energy plus expected discomfort and future recovery. More aggressive continuous release had a long false-vacancy excursion on the expanded run; it is not promoted. Bounded macro interventions and measured thermal recovery latch are separate safety research. Thermal error quantile memory updates only on factual matured t+2 temperature feedback.','', '## Four-arm causal recovery test','A common default continuation and new planner were applied to both exact native and cheaper initial four-step states. Native prefix and cheap prefix are byte-identical across their paired tails. `fourarm_factorial.csv` records the difference-in-differences and separates prefix state from the strength of the continuation policy. The aggressive first experiments showed closing savings in two selected states but opening harm; the first soft LP recovery policy made some default tails worse.','', '## Matched candidate bank','`branch_bank.csv` reports selected high-cost states and measured actual interventions under identical incumbent recovery, across 1/4/6/12/24/36-step horizons; the same-state aggregate effects are not whole-episode savings. Building/room risk is inferred only from observable public state. If contextual selector trained, its grouped leave-day-out results are development evidence, not independent climate generalization.','', '## Offline oracle and safety','Oracle diagnostic rows are marked separate and never counted as causal full scores. They supply actual current/future occupancy only to diagnostic actor, not intended live submission. Raw room occupancy and sensor readings remain evaluator-private. No repository code, PR or Kaggle submission changed. All runs obey authorized 10:07:39–11:07:39 UTC window.']
lines+=['','## Decision recommendation','Do not promote a same-building calibrated candidate or a regression merely because it matches an offline teacher. The room-first allocator must be combined with reliable arrival uncertainty, thermal-state estimation and actual closed-loop continuation tests. Report all prefix comparisons at the identical matched step count. The 8% target is not demonstrated unless a complete causal measured run reaches it.']

lines+=['','## Retrospective teacher versus deployable controller','The best three-day hindsight command schedule was 0.005137325 against V81 0.005689267. That is a 9.70% retrospective reduction, not a causal two-week score. In the first 864 matched steps, its opening loss was approximately 0.24396 summed vs 0.46424 guarded, and closing 0.55178 vs 0.70452; core was worse (3.63535 vs 3.55667). It delayed or skipped many AHUs at opening and avoided cooling rooms that would not be occupied, using information unavailable at deployment. Thus the useful lesson is room-specific marginal service and recovery, not hardcoding those command vectors.','The actual flow sensor responds at request t+1 and the transition temperature arrives at t+2; align learned feedback accordingly. The new multiscale ROM achieved 0.007712 K held-out-path and 0.083789 K held-out-day3 MAE under the selected same-building fit; this deterioration by day is evidence that the controller still needs reliable online thermal prediction.']

for q in pref:
 if q['oracle_diagnostic']:lines.append(f'- OFFLINE ORACLE {q["run"]}: {q["loss"]:.9f} first-864, {q["delta_guard_pct"]:+.3f}% vs guard; research-only.')

if bank:
 lines+=['','### Selected 36-step intervention arms', '|Variant|States|Wins|Summed loss delta|Worst delta|','|---|---:|---:|---:|---:|']
 for name,z in bsummary.sort_values('summed_delta').iterrows():lines.append(f'|{name}|{int(z.states)}|{int(z.wins)}|{z.summed_delta:.6f}|{z.worst_delta:.6f}|')
if openbank:
 lines+=['','### Opening comparisons (36-step actual simulator tails)', '|Variant|States|Wins|Summed loss delta|','|---|---:|---:|---:|']
 for name,z in ob.groupby('variant').agg(states=('step','count'),wins=('total',lambda x:int((x<0).sum())),summed_delta=('total','sum')).sort_values('summed_delta').iterrows():lines.append(f'|{name}|{int(z.states)}|{int(z.wins)}|{z.summed_delta:.6f}|')
if len(hrows)>2:
 lines+=['','### Independent building smoke test (Singapore 6, 864 ticks)', '|Run|Loss|Discomfort|Peak K|','|---|---:|---:|---:|']
 for z in hrows:lines.append(f'|{z["run"]}|{z["loss"]:.9f}|{z["comfort"]:.9f}|{z["peak_K"]:.3f}|')
 lines+=['This short same-climate test is not a full held-out climate acceptance test.']


lines+=['','## Novel candidate generation: learned trajectory motifs','Rather than fit a deterministic equation to teacher commands, learn a diverse public-state-conditioned library of four-step room/AHU command edits. The archive is split by source families and day. Timing, weekday, relative schedule and recent aggregate headcount are context; no actual loss or hidden room occupancy is allowed in the runtime query. These are command-coverage diagnostics only, not a simulator loss result.','|Model|Held-out favorable windows|Native zero-edit MAE|Motif menu MAE|Equal-budget repeat MAE|Better than zero|','|---|---:|---:|---:|---:|---:|']
for file in ['trajectory_motif_receipt.json','trajectory_motif_v2_receipt.json','trajectory_motif_v3_receipt.json']:
 p=r/'round4'/file
 if p.exists():
  q=json.load(p.open());v=q['mean_normalized_edit_mae'];lines.append(f'|{file.replace("_receipt.json","")}|{q["heldout_negative_windows"]}|{v["zero_edit"]:.4f}|{v["trajectory_codebook"]:.4f}|{v["same_candidates_repeated_first_edit"]:.4f}|{q["better_than_zero"]:.1%}|')

(out/'RESULTS.md').write_text('\n'.join(lines)+'\n');(out/'best.json').write_text(json.dumps({'best_all':best,'best_causal_guarded':causal},indent=2))
# 16:9 chart: matched full runs and phase contributions for V84 guard / new best.
ff=sorted(full,key=lambda q:q['loss'],reverse=True);fig,(ax,bx)=plt.subplots(1,2,figsize=(16,9),gridspec_kw={'width_ratios':[1.1,1.]});y=np.arange(len(ff));loss=np.array([q['loss']for q in ff]);colors=['#708090'if q['run']=='V81'else('#008a83'if q['run']==best['run']else '#66a7cf')for q in ff];ax.hlines(y,goal,loss,color=colors,linewidth=2,alpha=.65);ax.scatter(loss,y,c=colors,s=55,zorder=3);ax.set_yticks(y,[q['run'].replace('_4109','')for q in ff]);ax.axvline(goal,color='#bd5a35',ls='--',label='8% target');ax.set_xlim(goal*.97,max(loss)*1.02);ax.set_title('Matched mean loss and gap to target');ax.set_xlabel('Mean weighted loss (lower is better)');ax.legend()
for j,q in enumerate(ff):ax.text(loss[j]+.000001,j,f'{loss[j]:.6f}',va='center',fontsize=9)
for name,col in [('V81','#7f8c8d'),('V84_guard','#5278a0'),(causal['run'],'#008a83')]:
 v=arrays[name+'_losses'];bx.plot(np.arange(N),v[:,0].cumsum()/np.arange(1,N+1),label=name.replace('_4109',''),color=col,lw=2)
bx.axhline(goal,color='#bd5a35',ls='--');bx.set_xlabel('Five-minute decision');bx.set_ylabel('Running mean loss');bx.set_title('Closed-loop cumulative comparison');bx.legend();fig.suptitle('Room/AHU optimization and recovery · Singapore 7',fontsize=18);fig.tight_layout();fig.savefig(out/'comparison_16x9.png',dpi=150);plt.close(fig)
archive=r/'V85_round4_results.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5)as z:
 for p in sorted(out.iterdir()):z.write(p,p.name)
with zipfile.ZipFile(archive)as z:assert z.testzip() is None
print('BEST',json.dumps(best),'archive',archive.stat().st_size,flush=True)
