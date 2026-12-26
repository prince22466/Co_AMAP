"""Public-state ETA at actual AHU-start decision; actual future sensor labels only on FIT evaluation or supervised train."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,json
from pathlib import Path
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from learn import feat,P,D
HS=np.arange(3,13)
def build(r):
 f=np.load(P.parent/r['relative_npz']);x=f['X'];g=f['global_X'];T=x[:,:,0];d=x[:,:,1];gain=x[:,:,5];mem=x[:,:,6];sig=x[:,:,7];cur=x[:,:,8];idle=x[:,:,9];ff=np.isfinite
 lo=g[:,14,None];hi=g[:,15,None];prior=x[:,:,27];n=len(x);t=np.arange(n-13);a=x[t+1,:,25:34]; # exact ex-post candidate t available in the next public lag slot
 cold=T[t]<lo[t]-.25;hot=T[t]>hi[t]+.25;support=(prior[t]<.5)&(a[:,:,2]>.5)&(cold|hot)&(g[t,4,None]<12)&(g[t,16,None]>=2)
 # already-on episodes and repeated ticks are not new starts
 ih,rh=np.nonzero(support);valid=np.ones(len(ih),bool);bands=np.ones((len(ih),12),bool)
 delta=np.zeros(len(ih));th=np.zeros((len(ih),12))
 for j in range(1,13):
  u=T[ih+j,rh];bands[:,j-1]=(u>=lo[ih,0])&(u<=hi[ih,0]);valid &= ff(u)
  # represented signed room HVAC heat, NOT metered gas/electric consumption
  th[:,j-1]=np.abs(x[ih+j,rh,14])/12.
  valid &= ff(th[:,j-1])
 ready=np.full(len(ih),13,dtype=int)
 for h in HS[::-1]:
  mask=bands[:,h-3:h].all(1);ready[mask]=h
 f0=feat(*[x[ih,rh,i] for i in [0,1,8,9,10,11,21,12,14,6,7]])
 l=lo[ih,0];u=hi[ih,0];x0=T[ih,rh];cur0=cur[ih,rh];id0=idle[ih,rh];outside=x[ih,rh,21];sig0=sig[ih,rh];g0=gain[ih,rh];tank0=g[ih,6]
 gap=np.maximum(l-x0,x0-u);isheat=(x0<l)
 # Parent's documented capacity model; assumes current room temperature rather than AHU mean, no global true room labels
 air=1.2*1.006*2*np.sqrt(200/2000)*1.1;water=1000*4.18*.108*np.sqrt(20)/3600;mix=.7*cur0+.3*outside
 ea=np.clip(water*np.maximum(5,tank0-mix)/np.maximum(1,308.15-mix),air*.7/1.1,air)
 q=np.minimum(ea*np.maximum(1,308.15-cur0),water*np.maximum(5,tank0-mix)+ea*(mix-cur0))
 rateH=np.maximum(.25,.55*g0*np.maximum(.5,q)/(1+g0*ea)-np.maximum(0,cur0-id0))
 rateC=np.maximum(.25,.55*g0*air*np.maximum(1,cur0-285)/(1+g0*air)-np.maximum(0,id0-cur0))
 eta=np.clip(np.ceil(gap/np.where(isheat,rateH,rateC))+3,3,13)
 Z=np.column_stack([gap,isheat,eta,f0,a[ih,rh],tank0, g[ih,17],g[ih,2],g[ih,3]])
 # Cap at 65min; censored means "not ready by 60", not an observed successful 65-min time.
 Q=np.asarray([np.sum(row[1:(min(12,h))]) for row,h in zip(th,ready)])
 valid &= np.isfinite(Z).all(1)&np.isfinite(eta)
 return dict(X=Z[valid],eta=eta[valid],ready=ready[valid],thermal=Q[valid],climate=r['scenario']['climate'],scenario=r['scenario']['id'])
def main():
 ds=[build(r) for r in json.loads(P.read_text())['records']];out={}
 for c in set(x['climate'] for x in ds):
  tr=[u for u in ds if u['climate']!=c];ev=[u for u in ds if u['climate']==c];cat=lambda r,k:np.concatenate([u[k] for u in r])
  Xt=cat(tr,'X');Xe=cat(ev,'X');y=cat(tr,'ready');v=cat(ev,'ready');native=cat(ev,'eta')
  p=np.column_stack([(make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=1000)).fit(Xt,y<=h).predict_proba(Xe)[:,1] if len(np.unique(y<=h))==2 else np.full(len(v),np.mean(y<=h))) for h in HS])
  p=np.maximum.accumulate(p,1);pflat=np.column_stack([np.full(len(v),np.mean(y<=h)) for h in HS])
  # Restricted E[time to confirmation] in discrete steps 3..13, with final state representing right censoring.
  est=3.+(1.-p).sum(1);ep=3.+(1.-pflat).sum(1);q=cat(ev,'thermal');cost=make_pipeline(StandardScaler(),Ridge(alpha=15.)).fit(Xt,cat(tr,'thermal')).predict(Xe)
  gg=lambda vv:float(np.mean(vv));out[c]=dict(n=len(v),fit_n=len(y),ready_within60=int(np.sum(v<=12)),hours='actual starts before noon',native_phys_proxy_capped_mae_min=gg(abs(v-native))*5,train_prior_capped_mae_min=gg(abs(v-ep))*5,learned_capped_mae_min=gg(abs(v-est))*5,trained_prior_brier30=gg((pflat[:,3]-(v<=6))**2),learned_brier30=gg((p[:,3]-(v<=6))**2),physical_proxy_brier30=gg(((native<=6).astype(float)-(v<=6))**2),approx_abs_room_thermal_kwh=float(q.sum()),thermal_proxy_mae_kwh=gg(abs(q-np.maximum(0,cost))),thermal_train_mean_mae_kwh=gg(abs(q-np.mean(cat(tr,'thermal')))))
 (D/'eta_oof.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
