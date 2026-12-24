"""Reconcile source, seed, occupancy, changed commands and per-window measured losses."""
from pathlib import Path
import gzip,json,numpy as np,sys
def read(p):return json.loads(Path(p).read_text())
def traces(p):
 return json.load(gzip.open(p.replace('.json','-trace.json.gz'),'rt'))
def main(a,b):
 A,B=read(a),read(b)
 for k in ['scenario','config_sha','start','seed','steps','occupied','occupancy_hash']:
  assert A[k]==B[k],k
 def cmp(k):return dict(base=A[k],candidate=B[k],pct=(B[k]/A[k]-1)*100 if A[k] else None)
 out={'paired':True,'steps':A['steps'],'total':cmp('mean_loss'),'occupied':A['occupied'],'loss_component_pct':{k:100*(B['components'][k]/v-1) if v else None for k,v in A['components'].items()},'meter_delta_kwh':{k:B['meters'][k]-v for k,v in A['meters'].items()},'room_tail':{k:[A[k],B[k]] for k in ['cold','hot','worst_cold','worst_hot']},'actions_equal':A['action_hash']==B['action_hash'],'occupancy_hash':A['occupancy_hash']}
 try:
  ta,tb=traces(a),traces(b);out['n_changed_commands']=sum(x[2]!=y[2] or x[3]!=y[3] for x,y in zip(ta,tb));out['n_changed_action_by_day']=[sum(x[2]!=y[2] or x[3]!=y[3] for x,y in zip(ta[i:i+288],tb[i:i+288])) for i in range(0,len(ta),288)]
  out['measured_windows']=[]
  for i in range(0,len(ta),288):
   for j,k,name in [(0,12,'04-05'),(12,24,'05-06'),(24,36,'06-07'),(36,48,'07-08'),(48,180,'08-19'),(180,288,'19-04')]:
    x,y=ta[i+j:i+k],tb[i+j:i+k]
    if not x:continue
    def st(rt):
     z=[s for step in rt for s in step[4] if s[1]>0]
     p=np.sum([step[1] for step in rt],axis=0)
     return {'cost_ECD':p.tolist(),'occupied':len(z),'cold':sum(s[2]<s[3] for s in z),'hot':sum(s[2]>s[4] for s in z),'worst_cold':max([0.]+[s[3]-s[2] for s in z])}
    out['measured_windows'].append({'day':1+i//288,'window':name,'baseline':st(x),'model':st(y)})
 except FileNotFoundError: pass
 return out
if __name__=='__main__':print(json.dumps(main(sys.argv[1],sys.argv[2]),indent=2))
