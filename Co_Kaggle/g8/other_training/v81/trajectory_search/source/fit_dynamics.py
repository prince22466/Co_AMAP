"""Fit differential thermal response on actual matched trajectories using only
public temperature histories and issued commands. Future recorded readings
reconstruct historical state, no true occupancy or reward as model features."""
import json,sys,glob
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
root=Path(__file__).resolve().parent.parent;r=root/'trajectory_search'
meta=json.load(open(root/'delayed/meta.json'))
rmeta=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'))
R=30;names=sorted('room_'+str(i+1) for i in range(R));ai=np.array([meta['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names])
groups=[np.array([names.index(n)for n in gr])for gr in meta['ahu_zone_assignments'].values()]
ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rmeta['room_names'].index(n)for n in names])
X0=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r')
areas=X0[0,order,rmeta['room_features'].index('area_cells')].astype(float);areas=np.where(np.isfinite(areas)&(areas>0),areas,1.)
A=rmeta['thermal_constants']['AIR']
bs=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:866]
T0=295+5*np.array([x['public_obs']for x in bs],float)[:,meta['zone_temp_indices']]
B=T0[2:866];pre=T0[1:865];O=np.array([x['public_obs']for x in bs[:864]],float);outside=O[:,[184,199,214]];outside=np.where(outside>200,outside,295+10*outside)
C0=np.array([x['action']['continuous_action']for x in bs[:864]],float);D0=np.array([x['action']['discrete_action']for x in bs[:864]])
def power(C,D,T,H):
 peak=np.sqrt(np.maximum(1,5*(1+C[:,[1,4,7]])))
 flow=A*peak[:,ahi]*np.maximum(.1,(1+C[:,ai])/2)*D[:,:3][:,ahi]
 s=np.zeros((len(T),3))
 for j,ix in enumerate(groups):
  rc=np.clip((1+C[:,2+3*j])/2,0,.7);ret=(H[:,ix]*areas[ix]).sum(1)/areas[ix].sum()
  s[:,j]=np.minimum(295+10*C[:,3*j],rc*ret+(1-rc)*outside[:len(T),j])
 return flow*(s[:,ahi]-T)
Q0=power(C0,D0,B,pre)
taus=np.array([3,12,48,144,432],float)
def feature(d,e):
 # Same room current deviation, multiple relaxation times, AHU and building
 # deviations. Coupling shrinkage is learned from actual counterfactuals.
 avg=np.array([np.average(d[ix],weights=areas[ix])for ix in groups])[ahi]
 global_avg=np.average(d,weights=areas)
 other=(avg*0+global_avg)
 return np.concatenate([d[:,None],e.T,avg[:,None],other[:,None]],axis=1)
def trans(d,Q):
 em=np.zeros((len(taus),R));x=np.zeros((len(d),R,1+len(taus)+2+1))
 for t in range(1,len(d)):
  em+=(d[t-1]-em)/taus[:,None]
  x[t]=np.concatenate([feature(d[t-1],em),Q[t,:,None]],axis=1)
 return x
rrs=[];ys=[];names0=[]
for pattern in sys.argv[1:] or [str(r/'phase1')]:
 for fn in sorted(Path(pattern).glob('*/summary.json')):
  s=json.load(open(fn))
  if s['status']!='complete' or s['steps']!=864 or s['mode']=='baseline':continue
  rows=[json.loads(l)for l in open(fn.parent/'trace.jsonl')]
  # Reward zone temperatures match public measurements exactly at t+2.
  # Use those measured values only (labels for thermal identification).
  T=np.array([x['room_temp']for x in rows]);C=np.array([x['action']['continuous_action']for x in rows]);D=np.array([x['action']['discrete_action']for x in rows])
  H=np.vstack([pre[0],T[:-1]]);q=power(C,D,T,H)
  d=T-B
  rrs.append(trans(d,q-Q0));ys.append(d);names0.append(s['id'])
def fit(indices):
 xx=np.concatenate([rrs[i]for i in indices],axis=0);yy=np.concatenate([ys[i]for i in indices],axis=0)
 co=[]
 for j in range(R):
  a=xx[:,j];b=yy[:,j]
  # Robust constrained regression; modest ridge and stability limit on lag terms.
  scale=np.maximum(np.sqrt((a*a).mean(0)),1e-4);aa=a/scale
  reg=np.eye(a.shape[1])*.03
  # Encourage lag coefficients to sum <=1 via mild prior, then clamp if necessary.
  w,_=nnls(np.concatenate([aa,reg]),np.concatenate([b,np.zeros(a.shape[1])]))
  w=w/scale
  if w[:-1].sum()>.995:w[:-1]*=.995/w[:-1].sum()
  co.append(w)
 return np.array(co)
co=fit(range(len(rrs)))
print('names',names0,'coeff median',np.median(co,0),'gain range',co[:,-1].min(),co[:,-1].max())
cv=[]
for i in range(len(rrs)):
 w=fit([j for j in range(len(rrs))if j!=i]);err=(rrs[i]*w).sum(-1)-ys[i]
 # Convert explicit q-using-T residual to one-step temperature prediction residual
 cv.append({'trial':names0[i],'mae_K':float(np.abs(err[260:]).mean()),'p95_K':float(np.quantile(np.abs(err[260:]),.95))})
print(json.dumps(cv,indent=2))
out=r/'thermal_fit.json';out.write_text(json.dumps({'coef':co.tolist(),'taus':taus.tolist(),'training_arms':names0,'cv':cv,'features':['lag1','ema3','ema12','ema48','ema144','ema432','same_AHU_mean','building_mean','delta_net_kW']},indent=2))
