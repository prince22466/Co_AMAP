"""Recheck immutable pose files and their chord profiles; does not run a time-limited solver."""
from run import gate,line_info,global_info,Q
from refit import checks
from pathlib import Path
import numpy as np,json
_,_,_,gr,gt=gate();old=json.load(open('receipt.json'))['arms'];last=json.load(open('compression.json'))
for kind in ['releasedNoRelease','releasedRelease']:
 for stage in ['','_final']:
  v=np.loadtxt(kind+stage+'.csv',delimiter=',');a=(v[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
  ck=checks(v);expect=old[kind] if stage=='' else last[kind]['refits']['8.85000000']
  if not all(t['reason']=='ok' and abs(float(t['side'])-float(expect['v20'][k]['side']))<5e-12 for k,t in ck.items()):raise ValueError((kind,stage,ck))
  oldlive=line_info(v[:,:2],a,gr);glive=global_info(v[:,:2],a)
  if not all(abs(oldlive[s]['intersection']-expect['old_lines'][s]['intersection'])<5e-12 for s in oldlive):raise ValueError(oldlive)
  if not all(glive[s]['maximum_depth']==expect['global_lines'][s]['maximum_depth'] for s in glive):raise ValueError(glive)
  print(kind,stage or 'seed','side',ck['decimal']['side'],'geometry_accepted',len(ck),'old_locks',sum(t['intersection']>0 for t in oldlive.values()),'maximum_global_depth',[z['maximum_depth'] for z in glive.values()])
print('valid mixed integer-grid witness',gt)
