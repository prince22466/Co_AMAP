import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,numpy as np
from pathlib import Path
from hashlib import sha256
D=Path(__file__).parent
P=Path(os.environ['RECOVERY_FIT_INDEX'])
terms=['temperature','measured_delta','native_current_delta','native_idle_delta','slab_delta','slab_flux','outdoor_delta','env_flux','observed_power','thermal_memory','prediction_sigma']
def feat(T,dt,cur,idle,slab,sc,outer,ua,p,mem,sig):
 return np.stack((T-295,dt,cur-T,idle-cur,slab-T,sc*(slab-T),outer-T,ua*(outer-T),p,mem,sig),axis=-1)
def mats():
 rows=[]
 for record in json.loads(P.read_text())['records']:
  path=P.parent/record['relative_npz'];assert sha256(path.read_bytes()).hexdigest()==record['data_sha256']
  with np.load(path) as f:
   X=f['X'];G=f['global_X']; valid=f['X_valid']; ggood=f['global_valid']
   assert list(f['feature_names'][[0,1,8,9,10,11,21,12,14,6,7,27]])==['measured_K','delta_measured_K','current_pred_K','idle_pred_K','slab_K','slab_coupling','outdoor_K','ua_env','response_last_power_kW','thermal_memory','prediction_sigma_K','previous1_ahu_run']
  T=X[:,:,0];Z=feat(*[X[:,:,i] for i in [0,1,8,9,10,11,21,12,14,6,7]])
  A=np.zeros_like(T,dtype=bool);A[:-1]=(X[1:,:,27]==0)&valid[1:,:,27] # action t logged at t+1
  ok=(G[:,17,None]==0)&(G[:,2,None]==0)&(G[:,16,None]>=2)&np.all(valid[:,:,[0,1,8,9,10,11,21,12,14,6,7]],axis=2)&np.isfinite(Z).all(axis=2)
  # Public-clock boundary band: restrict accuracy diagnostics to last 3h before public comfort opening where sample support exists, but FIT broad offhours.
  hh=G[:,4,None]; pre=(G[:,3,None]>.5)
  n=len(T);anyrun=np.concatenate([np.zeros((1,T.shape[1]),np.int32),np.cumsum(~A,axis=0)])
  for h in range(2,14):
   i=np.arange(n-h)
   okh=(anyrun[i+h-1]==anyrun[i]) & ok[i] & valid[i+h,:,0] & np.isfinite(T[i+h])
   # Only coast requirements pre-open are used at decision, not future aggregate. Actual later occupancy not used even for label selection.
   t,r=np.nonzero(okh)
   base=X[t,r,9]-T[t,r]+.5*(X[t,r,9]-X[t,r,8])*(1.-np.power(X[t,r,6],h-2))/np.maximum(.05,1.-X[t,r,6])
   rows.append((record['scenario']['id'],record['scenario']['climate'],h,Z[t,r],T[t+h,r]-T[t,r],base,pre[t,0]))
 return rows
def stats(e,y):
 return dict(n=len(y),mae=float(np.mean(np.abs(e))) if len(y) else None)
def main():
 rows=mats();out={}
 for climate in sorted({r[1] for r in rows}):
  ck={'features':terms,'models':{}};metrics={}
  for h in range(2,14):
   pack=lambda rows,s:np.concatenate([r[s] for r in rows],axis=0)
   tr=[r for r in rows if r[1]!=climate and r[2]==h and int(r[0][-2:])%3!=0]
   ca=[r for r in rows if r[1]!=climate and r[2]==h and int(r[0][-2:])%3==0];ev=[r for r in rows if r[1]==climate and r[2]==h]
   X=pack(tr,3).astype(float); y=pack(tr,4).astype(float);mu=X.mean(axis=0);sd=np.maximum(X.std(axis=0),1e-5);Xs=(X-mu)/sd
   w=np.linalg.solve(Xs.T@Xs/len(y)+.02*np.eye(len(mu)),Xs.T@(y-y.mean())/len(y))/sd; bias=float(y.mean()-mu@w)
   Xc=pack(ca,3);yc=pack(ca,4);pc=Xc@w+bias;pre=pack(ca,6);resid=yc-pc
   # asym interval error covers both the in-domain scheduled pre-opening subset and source broad sample
   qq=np.quantile(resid,[.05,.95]);qc=np.quantile(resid[pre],[.05,.95]) if pre.sum()>=30 else qq
   lo=float(min(qq[0],qc[0],0));hi=float(max(qq[1],qc[1],0))
   ck['models'][h]=dict(w=w.tolist(),bias=bias,lo=lo,hi=hi)
   xe=pack(ev,3);ye=pack(ev,4);base=pack(ev,5);pe=xe@w+bias;pre=pack(ev,6)
   metrics[h]={}
   for lab,sel in [('all',np.ones(len(ye),bool)),('pre',pre)]:
    N=int(sel.sum());metrics[h][lab]=dict(n=N,train=len(y),calibration=len(yc),persist_mae=stats(ye[sel],ye[sel])['mae'],native_proxy_mae=stats(ye[sel]-base[sel],ye[sel])['mae'],learned_mae=stats(ye[sel]-pe[sel],ye[sel])['mae'],nominal90_coverage=float(np.mean(((ye-pe>=lo)&(ye-pe<=hi))[sel])) if N else None,interval_width_K=hi-lo)
  (D/(climate+'.json')).write_text(json.dumps(ck));out[climate]=metrics
 (D/'oof.json').write_text(json.dumps(out,indent=2));print({k:v[12]['pre'] for k,v in out.items()},flush=True)
if __name__=='__main__':main()
