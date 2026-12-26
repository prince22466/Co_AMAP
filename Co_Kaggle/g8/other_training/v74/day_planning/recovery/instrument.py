"""Reuses official benchmark (only add post-reward metering and standard aggregate attribution; no policy edits)."""
import argparse,os,json,hashlib,sys
from pathlib import Path
from types import SimpleNamespace
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,os.environ['RECOVERY_HARNESS'])
import v73_metrics as M
from datetime import datetime
import numpy as np
p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('case');p.add_argument('climate');args=p.parse_args()
D=Path(__file__).parent
pp=Path(os.environ['RECOVERY_HARNESS'])/'benchmark.py';src=pp.read_text();n=D/args.mode/(args.climate+'.ipynb');c=args.case
assert M.sha(pp)=='9a788de699f9d3a468fd02eab82e7d9c9299b9b2d61bc870f8a379f708cc2970'
def ins(text,needle,code):assert text.count(needle)==1;return text.replace(needle,needle+code)
src=src.replace("CASES=('tr-count01','tr-count04','tr-count05','tr-count07')","CASES=tuple('tr-count%02d'%j for j in range(1,10))")
src=ins(src,'stats=M.TrajectoryMetrics()','\n    vs=[]')
src=ins(src,'for k,v in meter(info).items():meters[k]+=v','\n                vs.append((info.start_timestamp.ToDatetime().isoformat(),bool(actual.sum()>0),list(meter(info).values()),[terms[k] for k in ("comfort","energy","carbon")]))')
src=ins(src,'report=stats.report(N)','\n    summarize(vs,args.out)')
def summarize(rs,out):
 from collections import Counter
 ks=['kWh_fan','kWh_compressor','kWh_gas','kWh_pump','kWh_ashp','comfort','energy','carbon']
 days=np.asarray([r[0][:10] for r in rs]);occ=np.asarray([r[1] for r in rs]);groups={}
 for d in np.unique(days):
  ix=np.flatnonzero(days==d);o=ix[occ[ix]]
  for i in ix:
   if not len(o):key='no_observed_occupancy_day'
   elif i<o[0]:key=('preopen_le60' if o[0]-i<=12 else ('preopen_65to180' if o[0]-i<=36 else 'preopen_gt180'))
   elif i>o[-1]:key='postclose'
   elif not occ[i]:key='within_day_vacancy'
   else:key='first60_occupied' if i-o[0]<12 else 'later_occupied'
   co=groups.setdefault(key,Counter());co.update(dict(zip(ks,rs[i][2]+rs[i][3])))
 out.with_suffix('.meters.json').write_text(json.dumps(groups,sort_keys=True,indent=2))
st={'__file__':str(pp),'__name__':'post_reward_timing_eval','summarize':summarize}
exec(compile(src,str(pp),'exec'),st)
out=D/args.mode/(c+'.json')
if out.exists():out=D/args.mode/(c+'.rerun.json')
a=SimpleNamespace(case=c,arm='v74',repo=Path(os.environ['RECOVERY_REPO']),fit_index=Path(os.environ['RECOVERY_FIT_INDEX']),v71=Path(os.environ['RECOVERY_V71_NOTEBOOK']),v72=Path(os.environ['RECOVERY_V72_NOTEBOOK']),notebook=n,pin=M.sha(n),out=out);st['main'](a)
if out.name.endswith('.rerun.json'):
 ref=M.read(D/args.mode/(c+'.json'));got=M.read(out);assert got['metrics']==ref['metrics'] and got['meters']==ref['meters'] and got['observation_sha256']==ref['observation_sha256'] and got['local_step_receipts']==ref['local_step_receipts']
