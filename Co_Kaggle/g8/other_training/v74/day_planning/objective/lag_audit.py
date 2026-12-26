"""Aggregate timing of paired occupied-room deterioration, suppress room IDs/labels."""
from pathlib import Path
import numpy as np,json
from summarize import r3path,read
def one(p):
 b=r3path(p.stem)
 if not b or not b.exists():return None
 j=read(p);s=j['local_step_receipts'];act=np.flatnonzero([i['active_value'] for i in s])
 X=np.load(b.with_suffix('.private-npz.npz'))['rooms'];Y=np.load(p.with_suffix('.private-npz.npz'))['rooms']
 def dev(z):return np.where(z[:,:,0]>0,np.maximum.reduce([z[:,:,2]-z[:,:,1],z[:,:,1]-z[:,:,3],np.zeros(z.shape[:2])]),0.)
 dx=dev(Y)-dev(X);r=int(act[-1])+1 if len(act) else len(X)
 ret={}
 for k,m in [('origin_day',np.arange(len(X))<r),('after_release_0to24h',(np.arange(len(X))>=r)&(np.arange(len(X))<r+288)),('after_release_over24h',np.arange(len(X))>=r+288)]:
    v=dx[m];h=v>0
    ret[k]=dict(worsened_count=int(h.sum()),worse_over_pt05_K=int(np.sum(v>.05)),worst_K=float(np.maximum(v,0.).max()) if v.size else 0.,
                improved_over_pt05_K=int(np.sum(v<-.05)),positive_delta_degree_minutes=float(np.maximum(v,0.).sum()*5),
                negative_delta_degree_minutes=float(np.minimum(v,0.).sum()*5))
 if dx.max()>0.:
    t=int(np.unravel_index(dx.argmax(),dx.shape)[0]);ret['worst_deterioration_hours_from_release']=float((t-r)/12)
 return {'case':p.stem,'windows':ret}
if __name__=='__main__':
 rr=[r for p in sorted(Path('dose').glob('tr-count*.json')) if (r:=one(p))]
 Path('dose-tail-timing.json').write_text(json.dumps({'scope':'exact matched FIT replay only, negative vs positive is directional improvement vs harm, not a significance threshold','cases':rr},indent=2)+'\n')
 print([(x['case'],x['windows'].get('worst_deterioration_hours_from_release')) for x in rr])
