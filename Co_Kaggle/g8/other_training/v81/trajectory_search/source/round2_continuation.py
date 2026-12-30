"""Warm-start penalty continuation from relaxed binary duty to near-integral
schedules; gradually fix extremes, then emit legal schedules for refinement.
Runs each stage as a separate optimizer, with durable output.
"""
import argparse,json,time,subprocess,sys,os
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--initial',required=True);p.add_argument('--source',required=True);p.add_argument('--deadline',type=float,required=True);p.add_argument('--fix',action='store_true');a=p.parse_args();r=Path(__file__).parent.resolve();root=r.parent
prior=a.initial;fix=np.full((864,3),-1.);meta=[];rawout=[];source=a.source;tag=a.tag
for stage,pen in enumerate([.00001,.00003,.00010,.00030,.001,.003]):
 if time.time()>a.deadline-330:break
 v=np.load(r/prior);u=v['u'];current=np.array(u);fraction=int(np.sum((u>.001)&(u<.999)))
 if a.fix:
  th=[.005,.025,.075,.15,.25,.5][stage];fix[(fix<0)&(u<=th)]=0;fix[(fix<0)&(u>=1-th)]=1
  # Don't force ambiguous values until later stages. Exact reoptimization
  # distributes cooling and thermal memory around decisions already fixed.
  np.savez_compressed(r/f'round2_cont_{tag}_{stage}_fix.npz',fix=fix)
 id=f'round2_cont_{tag}_{stage}';cfg=dict(id=id,source=source,mode='score_inferred',margin=.005,terminal=.004,relax_run=True,run_pad=48,binary_penalty=pen,iterations=160,outer=7,init_relaxed=prior,q_trust=25.,sat_trust=20.,p_trust=2.2)
 if a.fix:cfg['fixed_run_values']=f'round2_cont_{tag}_{stage}_fix.npz'
 settings=r/(id+'.json');out=r/(id+'_plans.json');settings.write_text(json.dumps([cfg]));print('STAGE',id,'fractional',fraction,'fixed',int(np.count_nonzero(fix>=0)),flush=True)
 with (r/(id+'.log')).open('w')as f:
  ret=subprocess.run([sys.executable,str(r/'round2_fft.py'),'--settings',str(settings),'--out',str(out),'--deadline',str(a.deadline)],stdout=f,stderr=subprocess.STDOUT,timeout=max(1,a.deadline-time.time()-120))
 if ret.returncode or not (r/(id+'_relaxed_solution.npz')).exists():break
 prior=id+'_relaxed_solution.npz';v=np.load(r/prior);u=v['u'];rr=json.load(open(str(out)+'.receipt.json'))[0];meta.append(dict(stage=id,penalty=pen,energy=rr['proxy_energy'],discomfort=rr['proxy_discomfort'],fractional=int(np.sum((u>.001)&(u<.999))),total_duty=u.sum(0).tolist(),fixed=int(np.count_nonzero(fix>=0))));print('DONE',json.dumps(meta[-1]),flush=True)
 # Candidate actual schedule requires fixed-run refinement; preserve all stages.
 for th in [0.2,.35,.5,.65]:
  run=(u>=th).astype(int);rawout.append(dict(id=f'{id}_th{th}',source=source,mode='score_inferred',run_schedule=run.tolist(),margin=.005,terminal=.004,outer=8,iterations=160,q_trust=25.,sat_trust=20.,p_trust=2.2))
 (r/f'round2_cont_{tag}_settings.json').write_text(json.dumps(rawout));(r/f'round2_cont_{tag}_receipt.json').write_text(json.dumps(meta,indent=2))
