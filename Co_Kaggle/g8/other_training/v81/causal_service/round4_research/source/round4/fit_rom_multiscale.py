"""Development-only thermal impulse identification from matched public
command/temperature contrasts. Does not read occupancy labels or scores.
Fit first 576 ticks of training trajectories; verify heldout paths and day3.
Compare denser physically positive timescale bases, not simulator internals.
"""
import argparse,json,glob,time,os
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import cholesky,solve_triangular
p=argparse.ArgumentParser();p.add_argument('--paths',type=int,default=128);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();r=Path(__file__).parent.parent.resolve();root=r.parent.parent
import socket,datetime
inv=json.load(open(r/'compute.json'));assert inv['date']=='2026-12-31'and inv['authorized_minutes']==60 and inv['resources'][0]['hostname']==socket.gethostname() and inv['resources'][0]['enabled'] and time.time()<a.deadline<=datetime.datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));names=sorted(rec['room_names']);ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names]);groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];idx=[rec['room_names'].index(n)for n in names];X=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=np.maximum(1.,X[0,idx,rec['room_features'].index('area_cells')].astype(float));air=rec['thermal_constants']['AIR'];R=len(names);N=864;out=X[:N,idx,rec['room_features'].index('outdoor_K')].astype(float);tm=X[0,idx,rec['room_features'].index('measured_K')].astype(float)
def read(path):
 b=[json.loads(l)for l in open(path)][:N]
 if len(b)!=N:return None
 T=np.array([z['room_temp']for z in b]);C=np.array([z['action']['continuous_action']for z in b]);D=np.array([z['action']['discrete_action']for z in b])
 if D[:,3].any():return None
 Q=np.zeros_like(T);prev=np.vstack([tm,T[:-1]])
 for j,ii in enumerate(groups):
  ret=prev[:,ii]@(area[ii]/area[ii].sum());rc=np.clip((1+C[:,j*3+2])/2,0,.7);S=np.minimum(295+10*C[:,j*3],rc*ret+(1-rc)*out[:,ii[0]]);a0=air*np.sqrt(np.maximum(0,5*(1+C[:,j*3+1])))[:,None]*np.clip((1+C[:,ai[ii]])/2,.1,1)*D[:,j,None];Q[:,ii]=a0*(S[:,None]-T[:,ii])
 return T,Q
T0,Q0=read(root/'delayed/results/baseline.jsonl');files=sorted(glob.glob(str(root/'trajectory_search/round2_*trials/*/trace.jsonl')));rng=np.random.default_rng(998802);order=rng.permutation(len(files));Q=[];Y=[];sources=[]
for i in order:
 if time.time()>a.deadline-180:break
 v=read(files[i]);
 if v is None:continue
 t,q=v;dq=q-Q0;dy=t-T0
 if np.max(abs(dq))<1.e-7 or not np.isfinite(dq).all() or not np.isfinite(dy).all():continue
 Q.append(dq.astype(np.float32));Y.append(dy.astype(np.float32));sources.append(Path(files[i]).parent.name)
 if len(Q)%20==0:print('read',len(Q),flush=True)
 if len(Q)>=a.paths:break
Q=np.stack(Q);Y=np.stack(Y);K=len(Q);train=int(K*.8);assert K>=40
print('training paths',train,'holdout',K-train,flush=True)
def fit(taus,name,ridge=1e-5):
 alpha=1/np.asarray(taus,float);E=np.zeros((K,len(alpha),R),np.float32);Z=np.empty((K,N,1+len(alpha),R),np.float32)
 for t in range(N):
  Z[:,t,0]=Q[:,t];Z[:,t,1:]=E;E+=alpha[None,:,None]*(Q[:,t,None]-E)
 Z=Z.reshape(K,N,-1);X=Z[:train,:576].reshape(-1,Z.shape[-1]).astype(np.float64);Yt=Y[:train,:576].reshape(-1,R).astype(np.float64)
 # positive linear response coefficients, ridge to suppress unsupported room
 # coupling (state-space transfer across time known only from observations).
 XtX=X.T@X;XtY=X.T@Yt;reg=np.maximum(1e-4,np.diag(XtX)*ridge);L=cholesky(XtX+np.diag(reg),lower=True);GG=np.zeros((X.shape[1],R))
 for j in range(R):
  y=solve_triangular(L,XtY[:,j],lower=True);GG[:,j]=nnls(L.T,y,maxiter=5000)[0]
 G=GG.reshape(1+len(alpha),R,R).transpose(0,2,1);pred=Z@GG;res={}
 for key,sl,ts in [('train',slice(None,train),slice(0,576)),('heldout_path',slice(train,None),slice(0,576)),('day3',slice(None),slice(576,None)),('heldout_day3',slice(train,None),slice(576,None))]:
  e=pred[sl,ts]-Y[sl,ts];res[key]={'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e*e))),'max':float(np.max(abs(e)))}
 print(name,json.dumps(res),flush=True);diag=np.diagonal(G,axis1=1,axis2=2);scaled=diag[0]*np.sqrt(area);coef=diag/np.maximum(diag[:1],1e-8)
 np.savez_compressed(r/'round4'/f'{name}.npz',G=G,taus=np.asarray(taus),area=area,room_names=np.array(names),generic_gain=np.median(scaled),generic_decay=np.median(coef,axis=1));return res
results={}
for name,taus,ridge in [('rom_fit7',[2,5,12,32,96,288,864],1e-5),('rom_fit12',[1.,1.4,2.,3.,5.,8.,12.,24.,48.,96.,288.,864.],1e-5),('rom_fit12_ridge',[1.,1.4,2.,3.,5.,8.,12.,24.,48.,96.,288.,864.],1e-4),('rom_fit15',[1.,1.2,1.5,2.,3.,4.5,7.,10.,15.,24.,48.,96.,192.,384.,864.],1e-5)]:
 if time.time()>a.deadline-120:break
 results[name]=fit(taus,name,ridge)
(r/'round4/rom_multiscale_receipt.json').write_text(json.dumps({'total_paths':K,'train_paths':train,'fit_steps':576,'sources':sources,'results':results},indent=2));print('DONE',flush=True)
