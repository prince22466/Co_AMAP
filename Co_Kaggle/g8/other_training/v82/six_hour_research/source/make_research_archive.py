"""Generate compact reproducibility archive; never exports target traces."""
import json,shutil,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).parent.resolve();out=Path(sys.argv[1]).resolve();out.mkdir(exist_ok=True,parents=True)
src=out/'source';res=out/'results';src.mkdir(exist_ok=True);res.mkdir(exist_ok=True)
for f in sorted(R.glob('*.py')):
 if f.name.endswith('.source.py') or f.name.endswith('.overlay.py'):continue
 shutil.copyfile(f,src/f.name)
for f in ('run_corrected_bank.sh',):
 shutil.copyfile(R/f,src/f)
for name in ('teacher_models','branch_verified_model','branch_rich_model','empirical_models'):
 p=R/name/'receipt.json'
 if p.is_file():shutil.copyfile(p,res/(name+'_receipt.json'))
for f in ('raw_pulse_compact.receipt.json','test_teacher_build.json','vacancy_headroom_diagnostic.json','pulse_interaction_diagnostic.json','final_comparison.json','streak_raw_heat.receipt.json','raw_heat_standalone_parity.json'):
 if (R/f).is_file():shutil.copyfile(R/f,res/f)
# Final parity is a compact receipt; notebook and raw trace stay private
# pending explicit promotion approval.
if (R/'final_parity/receipt.json').is_file():shutil.copyfile(R/'final_parity/receipt.json',res/'final_parity_receipt.json')
if (R/'final_compact_probe/receipt.json').is_file():shutil.copyfile(R/'final_compact_probe/receipt.json',res/'final_compact_probe_receipt.json')
keep=['case','mode','physics','status','seed','steps','target','last_timestamp','mean_losses','meter_kWh','peak_excursion_K','runtime_seconds','mean_controller_ms','same_baseline_action','water_on_steps','counters','physical_balance','notebook_sha','config_sha','tuning','tuning_sha','tuning_embedded_in_notebook','branch_model_sha','branch_fixed','branch_min_gain','branch_cooldown','v83_config']
base=.005357665198050292;original=.005511301218867411;target=original*.92
complete=[];partial=[];stages={}
for d in sorted((R/'runs').iterdir()):
 if not d.is_dir() or d.name=='screen864':continue
 cs=[];ps=[]
 for f in sorted(d.glob('*/summary.json')):
  s=json.loads(f.read_text());row={k:s[k] for k in keep if k in s};row['stage']=d.name;row['name']=f.parent.name
  if s.get('status')=='complete' and s.get('steps')==4109 and s.get('physics')=='stock':
   row['reduction_vs_original_pct']=100*(1-s['mean_losses']['total']/original);row['reduction_vs_promoted_pct']=100*(1-s['mean_losses']['total']/base);cs.append(row)
  else:ps.append(row)
 # Keep physically complete scores separate from live/stopped prefixes.
 complete.extend(cs);partial.extend(ps)
 (res/(d.name+'_closed_loop.json')).write_text(json.dumps(dict(complete=cs,partial=ps),indent=2,allow_nan=False))
 stages[d.name]=dict(complete=len(cs),noncomplete=len(ps))
complete.sort(key=lambda r:r['mean_losses']['total'])
best=complete[0] if complete else None
safe=[r for r in complete if r['peak_excursion_K']<=.219482421875 and r['mean_losses']['comfort']<=2.215791910637484e-5*1.25]
summary=dict(checked_at_utc=datetime.now(timezone.utc).isoformat(),original_V81=original,promoted_V81=base,target=target,complete_full=len(complete),noncomplete_full=len(partial),stages=stages,best=best,best_at_most_native_peak_and_125pct_native_comfort=min(safe,key=lambda r:r['mean_losses']['total'])if safe else None,leaderboard=[{k:r[k]for k in ('stage','name','mean_losses','peak_excursion_K','reduction_vs_original_pct','reduction_vs_promoted_pct')}for r in complete],target_met=bool(best and best['mean_losses']['total']<=target))
(res/'full_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
# Model receipt only; no underlying branches, public state vectors, inferred traces, or evaluator labels.
(src/'full_configs.json').write_text(json.dumps({r['stage']+'/'+r['name']:r.get('tuning',{}) for r in complete+partial},indent=2))
hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(out.rglob('*'))if p.is_file()and p.name!='archive_hashes.json'}
(res/'archive_hashes.json').write_text(json.dumps(hashes,indent=2))
print(json.dumps(dict(complete=len(complete),partial=len(partial),best=best['mean_losses']['total']if best else None,files=len(hashes))))
