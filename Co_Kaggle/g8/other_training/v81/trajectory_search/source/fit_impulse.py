"""Nonnegative convolutional thermal impulse response identification.
Fit from aligned PUBLIC readings and commands across actual earlier trials.
Physical diffusion is approximately linear for a fixed building, outdoor
convection and exogenous heat gains. Differential power cancels those gains.
No hidden room occupancy or objective features. Whole-trajectory holdouts."""
import json,sys,time,glob
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'))
R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names])
groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r')
area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.)
A=rec['thermal_constants']['AIR']
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3]
obs=np.array([b['public_obs']for b in B],float);tr=295+5*obs[:,m['zone_temp_indices']]
T=tr[2:N+2];Pre=tr[1:N+1];weather=obs[:N,[184,199,214]];weather=np.where(weather>200,weather,295+10*weather)
C=np.array([b['action']['continuous_action'] for b in B[:N]],float);D=np.array([b['action']['discrete_action']for b in B[:N]])
def power(c,d,t,pre,o=None):
 peak=np.sqrt(np.maximum(1,5*(1+c[:,[1,4,7]])));f=A*peak[:,ahi]*np.maximum(.1,(1+c[:,ai])/2)*d[:,:3][:,ahi]
 S=np.zeros((N,3))
 for j,ix in enumerate(groups):
  rc=np.clip((1+c[:,2+3*j])/2,0,.7);ret=(pre[:,ix]*area[ix]).sum(1)/area[ix].sum()
  mix=rc*ret+(1-rc)*weather[:,j];S[:,j]=np.minimum(295+10*c[:,3*j],mix)
 # measured AHU supply SAT sensor is 1 callback delayed and physical K.
 # For dry operation it equals computed set point exactly.
 if o is not None:
  ss=o[1:min(N+1,len(o)),[191,206,221]]
  valid=(ss>270)&(ss<330)&(d[:len(ss),:3]>0)
  # Only trust if sensor matches commanded supply within tolerance; use
  # reconstructed mix otherwise, preventing incorrect lag contamination.
  same=valid&(np.abs(ss-S[:len(ss)])<.5)
  S[:len(ss)]=np.where(same,ss,S[:len(ss)])
 return f*(S[:,ahi]-t)
Q0=power(C,D,T,Pre,obs)
taus=np.array([1.,2.,4.,8.,16.,32.,64.,128.,256.,512.,1024.])
L=len(taus);dim=(L+1)*R
def feat(q):
 E=np.zeros((L,R));F=np.zeros((N,dim),np.float64)
 for t in range(N):
  F[t]=np.r_[q[t],E.ravel()]
  E+=(q[t]-E)/taus[:,None]
 return F
X0=[];Y0=[];arms=[]
# Include diverse complete physical trajectories, not just selected low-loss
# ones. Hold out entire arms for forecast accuracy. Use only observed temps
# and commands, even when original optimizer was an oracle diagnostic.
for batch in ['phase1','phase2','phase3','probes','cycles','score_trials','beam_trials','fixed_ahu_trials','warmup_trials']:
 paths=list((r/batch).glob('*/summary.json'))
 # Cap redundant variants; probe arms all retained to identify coupling.
 if batch not in ('phase1','probes'):
  paths=sorted(paths,key=lambda p:p.parent.name)[::2]
 for fn in paths:
  s=json.load(open(fn))
  if s['status']!='complete' or s['steps']!=N or s['mode']=='baseline':continue
  rows=[json.loads(l)for l in open(fn.parent/'trace.jsonl')]
  t=np.array([q['room_temp']for q in rows]);c=np.array([q['action']['continuous_action']for q in rows]);d=np.array([q['action']['discrete_action']for q in rows]);o=np.array([q['public_obs']for q in rows])
  pre=np.vstack([Pre[0],t[:-1]]);q=power(c,d,t,pre,o)
  X0.append(feat(q-Q0));Y0.append(t-T);arms.append(s['id'])
  if len(arms)%20==0:print('loaded',len(arms),flush=True)
rng=np.random.default_rng(42);hold=np.sort(rng.choice(len(arms),max(6,len(arms)//8),replace=False));fit=[i for i in range(len(arms))if i not in set(hold)]
def build(indices):
 n=0;gram=np.zeros((dim,dim));cross=np.zeros((dim,R))
 for i in indices:
  x=X0[i];y=Y0[i];gram+=x.T@x;cross+=x.T@y;n+=len(x)
 scale=np.maximum(1e-5,np.sqrt(np.diag(gram)/n));gram=gram/scale[:,None]/scale[None,:];cross=cross/scale[:,None]
 # Stable ridge prior; all learned impulse coefficients nonnegative.
 gram+=np.eye(dim)*.0001*n
 U=np.linalg.cholesky(gram).T
 W=np.zeros((R,dim))
 for j in range(R):
  v=np.linalg.solve(U.T,cross[:,j])
  w,_=nnls(U,v,maxiter=10*dim);W[j]=w/scale
 return W
W=build(fit);rows=[]
for i in hold:
 err=X0[i]@W.T-Y0[i];rows.append(dict(id=arms[i],mae_K=float(np.abs(err[260:]).mean()),p95_K=float(np.quantile(np.abs(err[260:]),.95)),max_K=float(abs(err).max())))
print(json.dumps(rows,indent=2),flush=True)
print('median MAE',np.median([q['mae_K']for q in rows]),flush=True)
W=build(range(len(arms)));G=W[:,:R];H=W[:,R:].reshape(R,L,R)
print('G diag',np.diag(G).min(),np.diag(G).max(),'cross fraction',((G.sum(1)-np.diag(G))/G.sum(1)).mean(), 'condition',np.linalg.cond(G),flush=True)
out=r/'impulse_fit.npz';np.savez_compressed(out,G=G,H=H,taus=taus)
(r/'impulse_fit_receipt.json').write_text(json.dumps({'arms':arms,'holdout':rows,'median_mae_K':float(np.median([q['mae_K']for q in rows])),'G_condition':float(np.linalg.cond(G)),'G_diag_range':[float(np.diag(G).min()),float(np.diag(G).max())]},indent=2))
