"""Observational multi-step recovery temperature/energy proxy. Future realized commands supplied as if a known PLAN; outputs are not timestamp-available unconstrained predictions."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,json
from learn import feat,P,D
AIR=1.2*1.006*2*np.sqrt(200/2000); WATER=1000*4.18*.108*np.sqrt(20)/3600
HS=(2,4,6,9,12)
def build(r):
 p=P.parent/r['relative_npz'];f=np.load(p);X=f['X'];G=f['global_X'];roomahu=f['ahu_index'];ix={k:i for i,k in enumerate(f['feature_names'])}
 n=len(X);T=X[:,:,0];Z=feat(*[X[:,:,i] for i in [0,1,8,9,10,11,21,12,14,6,7]])
 # Origin clocks observable. Evaluate A. all pre-public-schedule, B. service schedule but still building-empty, both before noon.
 ok=np.isfinite(Z).all(2)&(G[:,17,None]==0)&(G[:,4,None]<12)&(G[:,16,None]>=2)
 room=roomahu;prior=np.roll(X[:,:,25:34],-1,axis=0);assert np.array_equal(prior[:-2],X[2:,:,34:43],equal_nan=True)
 base=[];A=[]
 for h in HS:
  k=np.arange(n-h);current=X[k,:,8].astype(float);idle=X[k,:,9].astype(float);x0=T[k].astype(float);weather=X[k,:,21].astype(float);tank=G[k,6,None].astype(float)
  gain=X[k,:,5].astype(float);mem=X[k,:,6].astype(float);physT=current.copy();free=idle.copy()
  w_early=np.zeros(x0.shape);w_late=w_early.copy();w_res=w_early.copy();qpos=w_early.copy();qneg=w_early.copy();cost_fan=w_early.copy();cost_boiler=w_early.copy()
  w_area=X[k,:,24].astype(float)
  for j in range(h-1):
   a=prior[k+j];damp,v,run,sat_n,press,recirc_n,w_run,w_temp,w_press=map(lambda k:a[:,:,k].astype(float),range(9))
   peak=np.maximum(1.,np.sqrt(np.maximum(0.,5.*(press+1.))));air=AIR*peak*np.maximum(.10,.5*(damp+1))*run
   ret=np.empty_like(x0)
   for u in np.unique(room):
    s=room==u;ww=w_area[:,s];ww=ww/ww.sum(1,keepdims=True)
    ret[:,s]=np.sum(physT[:,s]*ww,axis=1)[:,None];air[:,s]*=np.minimum(1.,20*1.2*1.006/np.maximum(air[:,s].sum(1,keepdims=True),1e-10))
   recirc=np.minimum(.7,.5*(recirc_n+1));mix=recirc*ret+(1.-recirc)*weather;sat=295+10*sat_n;supply=np.minimum(sat,mix)
   water=np.sqrt(np.maximum(0.,.5*(w_press+1)))*.5*(v+1)*w_run
   reheat=np.minimum(np.minimum(WATER*water,air)*np.maximum(0.,tank-supply),air*np.maximum(0.,308.15-supply))
   xnew=(free+gain*(air*supply+reheat))/(1.+gain*air);qu=supply*air+reheat-air*xnew
   # Only use origin-zero weather/tank and explicit supplied command path; sparse future actuation is not a forecast of the actual later controller.
   effect=xnew-free;free=xnew+mem*(xnew-physT)-gain*qu;physT=xnew
   w_early+=effect*(j<(h-1)/2);w_late+=effect*(j>=(h-1)/2);w_res=.6*w_res+effect;qpos+=np.maximum(0,effect);qneg+=np.minimum(0,effect)
   cost_fan+=air*peak*peak/12.;cost_boiler+=reheat/12.
  a=np.stack((physT-x0,w_early,w_late,w_res,qpos,qneg),axis=-1)
  z=np.concatenate((Z[k],a),axis=2);y=T[k+h]-x0
  use=ok[k]&np.isfinite(z).all(2)&np.isfinite(y)
  jj,rr=np.nonzero(use);allm=G[k,2,None]+np.zeros_like(x0);active=(qpos-qneg>1e-5)
  yield h,dict(X=z[jj,rr],y=y[jj,rr],p=(physT-x0)[jj,rr],active=active[jj,rr],inservice=allm[jj,rr]>0)
def main():
 rows=json.loads(P.read_text())['records'];data={}
 for r in rows:
  for h,ds in build(r):data[(r['scenario']['climate'],r['scenario']['id'],h)]=ds
 res={}
 for h in HS:
  res[h]={}
  for out in ('fairbanks','phoenix','singapore'):
   val=[a for (c,i,q),a in data.items() if q==h and c==out];tr=[a for (c,i,q),a in data.items() if q==h and c!=out and int(i[-2:])%3!=0];cal=[a for (c,i,q),a in data.items() if q==h and c!=out and int(i[-2:])%3==0]
   cat=lambda r,k:np.concatenate([x[k] for x in r]);xt=cat(tr,'X');y=cat(tr,'y')-cat(tr,'p');mu=xt.mean(0);sd=np.maximum(1e-5,xt.std(0));xt=(xt-mu)/sd
   w=np.linalg.solve(xt.T@xt/len(y)+.02*np.eye(xt.shape[1]),xt.T@(y-y.mean())/len(y));pred=lambda r:cat(r,'p')+y.mean()+(cat(r,'X')-mu)/sd@w
   yl=cat(cal,'y');pp=pred(cal);lo,hi=np.quantile(yl-pp,[.05,.95]);target=cat(val,'y');p=pred(val);ref=cat(val,'p')
   rs={}
   for key,m in [('all',np.ones(len(p),bool)),('with_active_command',cat(val,'active')),('prepublic',~cat(val,'inservice')),('late_unoccupied',cat(val,'inservice'))]:
    csub=(cat(cal,'active') if key=='with_active_command' else ((~cat(cal,'inservice') if key=='prepublic' else cat(cal,'inservice')) if key=='late_unoccupied' or key=='prepublic' else np.ones(len(pp),bool)))
    clo,chi=np.quantile((yl-pp)[csub],[.05,.95])
    rs[key]=dict(conditional_calibration_n=int(csub.sum()),conditional90_width_K=float(chi-clo),conditional90_coverage=float(np.mean(((target-p>=clo)&(target-p<=chi))[m])),physics_p95_abs_K=float(np.quantile(np.abs(target-ref)[m],.95)),n=int(m.sum()),physical_MAE_K=float(np.mean(abs(target-ref)[m])),learned_MAE_K=float(np.mean(abs(target-p)[m])),coverage90=float(np.mean(((target-p>=lo)&(target-p<=hi))[m])),p95_abs_error_K=float(np.quantile(np.abs(target-p)[m],.95)))
   res[h][out]=rs
 (D/'action_oof.json').write_text(json.dumps(res,indent=2));print({h:res[h]['fairbanks']['all'] for h in HS})
if __name__=='__main__':main()
