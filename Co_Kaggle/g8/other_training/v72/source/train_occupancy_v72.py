"""Fit V72 from registered train trajectories, calibrate once on separate cal.
This program has NO acceptance loader. Genuine learned NumPy neural model.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[_v]='1'
import numpy as np
from scipy.special import gammaln,digamma
from scipy.optimize import minimize
from occupancy_model_v72 import (V72_FORMAT,V72_FEATURE_WIDTH,V72_CALIBRATION_HEADS,V72FeatureBuilder,V72Inference,v72_sigmoid,v72_softplus,v72_softmax,v72_forward,v72_dm_current,v72_admission,v72_calibrate,v72_valid_total)
from spec import ROOM_FEATURES,GLOBAL_FEATURES
V71_SHA='8047920f9e47e26515d3f9ae8b5548ece5f66846976dd3f8bc3aa4cb35abec66'
PRIOR_SHA='bb82cfd9956942d0692a2389875de63f988e31d766d3320730550ca08400dcaa'
PANEL_SHA='421d2e31bafe9d07be362520089af4573e92541b60c0ed64ddcefafee61bd7df'
VIEW_SHA={'train':'8c237172e2ef97a152a056d726df6c7d295a07fa45d5f13569d351dd0b1f8d69','calibration':'d0f9fab5920c05b1d424acd9ded161984791552e423421ce4a175882babc81be'}
COLLECTOR_SHA='a054bac63aa41df9e66d6e3ee406191cb16d02c79a3da7ce3bc16652f1c71bb5'
TRAIN_IDS={f'tr{i:02}' for i in range(1,10)};CAL_IDS={f'ca{i:02}' for i in range(1,4)};INNER_IDS={'tr03','tr06','tr09'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def ensure(ok,msg):
 if not ok:raise ValueError(msg)
def sigmoid(x):return v72_sigmoid(x)
def valid_y(y):return np.isfinite(y)&(y>=0)
def integer_y(y):return valid_y(y)&(np.abs(y-np.rint(y))<1e-5)
def div(n,d):return float(n/d) if d else None

def approved_plans(manifest):
 ensure(sha(manifest)==PANEL_SHA,'unapproved occupancy manifest');m=read(manifest);ensure(m['kind']=='occupancy','not occupancy panel');fit=[p for p in m['plans'] if p['split']=='train'];cal=[p for p in m['plans'] if p['split']=='calibration'];ensure({p['id'] for p in fit}==TRAIN_IDS and {p['id'] for p in cal}==CAL_IDS,'unexpected fit/cal ids')
 ensure(all(p['steps']==1152 for p in fit) and all(p['steps']==864 for p in cal),'fit/cal time horizon changed')
 for key in ('building_group','weather_group','climate_group'):
  ensure(not ({p[key] for p in fit}&{p[key] for p in cal}),f'leaked calibration {key}')
 return fit,cal

def raw_episode(root,p):
 ensure(p['split'] in ('train','calibration') and p['id'] in TRAIN_IDS|CAL_IDS,'trainer may not read acceptance or other trajectory');d=Path(root)/'episodes'/p['id'];r=read(d/'receipt.json');ensure(r['plan']==p and r['steps']==p['steps'] and r['notebook_sha256']==V71_SHA,'factual source/plan mismatch')
 ensure(r['registered_panel_sha256']==PANEL_SHA and r['registered_view_sha256']==VIEW_SHA[p['split']] and r['source_code_sha256']==COLLECTOR_SHA,'registered collection source/view mismatch')
 ensure(sha(d/'data.npz')==r['data_sha256'],'dataset byte mismatch')
 ensure(r['all_decision_count_reconciliations']==p['steps'] and r['all_reward_t_minus2_checks']==p['steps']-2 and r['all_public_clock_checks']==p['steps'],'factual receipt time/count checks failed')
 ensure(r['headcount_normalizer']==0.0 and r['max_headcount_integer_reconciliation_error']<1e-4 and sha(d/'config.gin')==p['config_sha256']==r['actual_config_sha256'],'factual normalizer/config mismatch')
 with np.load(d/'data.npz',allow_pickle=False) as z:
  ensure(tuple(z['feature_names'].tolist())==tuple(ROOM_FEATURES) and tuple(z['global_feature_names'].tolist())==tuple(GLOBAL_FEATURES),'feature schema mismatch')
  x={k:np.array(z[k]) for k in ('X','global_X','X_valid','global_valid','count_now','count_action','native_vacant','decision_time','label_start','label_end','action_label_start','action_label_end','action_sha')}
  cx={k:np.asarray(z[k],bool) for k in ('raw_schedule_now','raw_schedule_soon','native_ctx_now','native_ctx_empty','native_ctx_eod','native_gate')}
  ensure(np.array_equal(z['raw_schedule'],np.column_stack([cx['raw_schedule_now'],cx['raw_schedule_soon']]).astype(np.float32)),'raw schedule arrays mismatch')
 T,R=p['steps'],p['num_rooms'];ensure(x['X'].shape==(T,R,43) and x['global_X'].shape==(T,18) and x['count_now'].shape==x['count_action'].shape==x['native_vacant'].shape==(T,R),'factual array shape mismatch')
 ensure(x['X_valid'].shape==x['X'].shape and x['global_valid'].shape==x['global_X'].shape and np.array_equal(x['X_valid'],np.isfinite(x['X'])) and np.array_equal(x['global_valid'],np.isfinite(x['global_X'])),'feature validity mismatch')
 ensure(all(z.shape==(T,) for z in cx.values()),'native context shape mismatch')
 import datetime
 def tm(v):
  vals=[]
  for a in v:
   z=datetime.datetime.fromisoformat(str(a).replace('Z','+00:00'))
   # Match collector stamp(): simulator local-naive clock is serialized on the evaluator's UTC timeline. Never use host timezone.
   if z.tzinfo is None:z=z.replace(tzinfo=datetime.timezone.utc)
   vals.append(z.timestamp())
  return np.array(vals)
 tt=tm(x['decision_time']);ensure(np.all(np.diff(tt)==300) and np.array_equal(tm(x['label_start']),tt-300) and np.array_equal(tm(x['label_end']),tt) and np.array_equal(tm(x['action_label_start']),tt+300) and np.array_equal(tm(x['action_label_end']),tt+600),'factual label/timestamp alignment mismatch')
 ensure(np.array_equal(x['count_action'][:-2],x['count_now'][2:]),'reward count t vs observation count t+2 mismatch')
 now=x['count_now'].astype(float);act=x['count_action'].astype(float);total=x['global_X'][:,GLOBAL_FEATURES.index('headcount_gateway')].astype(float)
 ensure(valid_y(now).all() and valid_y(act).all(),'invalid occupancy truth');ensure(np.array_equal(now.sum(axis=1).astype(int),total.astype(int)) and np.all(np.abs(total-np.rint(total))<1e-5),'aggregate integer truth mismatch')
 service=cx['native_ctx_now']&~cx['native_ctx_empty']&~cx['native_ctx_eod']&(total>0)
 x.update(context=cx,total=total,service=service,plan=p,source_hashes={'data_sha256':r['data_sha256'],'registered_view_sha256':r['registered_view_sha256'],'receipt_sha256':sha(d/'receipt.json')});return x

def prep_episode(root,p,cache):
 cache=Path(cache)/p['id'];current=Path(root)/'episodes'/p['id'];src={k:sha(Path(__file__).with_name(k)) for k in ('occupancy_model_v72.py','occupancy_model.py','spec.py')}
 if cache.exists():
  e=load_cache(cache);r=e['receipt'];ensure(r['plan']==p and r['feature_source_hashes']==src and r['input_hashes']['receipt_sha256']==sha(current/'receipt.json') and r['input_hashes']['data_sha256']==sha(current/'data.npz'),'existing cache provenance mismatch');return e
 x=raw_episode(root,p);cache.mkdir(parents=True,exist_ok=False);T,R=x['count_now'].shape
 f=np.lib.format.open_memmap(cache/'features.npy',mode='w+',dtype=np.float32,shape=(T,R,V72_FEATURE_WIDTH));supported=np.zeros(T,bool);b=V72FeatureBuilder()
 for t in range(T):
  z,ok,total=b.one(x['X'][t],x['global_X'][t],x['X_valid'][t],x['global_valid'][t],(x['context']['raw_schedule_now'][t],x['context']['raw_schedule_soon'][t]),reset=t==0);f[t]=z;supported[t]=ok
 f.flush();del f
 now=x['count_now'].astype(np.float32);future=x['count_action'].astype(np.float32);total=x['total'].astype(np.float32);op=np.zeros(T,float);opening_valid=np.zeros(T,bool)
 for t in range(T-6):
  if total[t]==0:opening_valid[t]=True;op[t]=float((total[t+1:t+7]>0).any())
 np.savez_compressed(cache/'labels.npz',now=now,action=future,total=total,opening=op,opening_valid=opening_valid,supported=supported,service=x['service'],native=x['native_vacant'])
 write(cache/'receipt.json',{'plan':p,'input_hashes':x['source_hashes'],'feature_source_hashes':src,'feature_sha256':sha(cache/'features.npy'),'labels_sha256':sha(cache/'labels.npz'),'shape':[T,R,V72_FEATURE_WIDTH],'supported_steps':int(supported.sum()),'room_ticks':T*R,'positive_opening_examples':int((op>0).sum()),'opening_eligible_empty_prefix_ticks':int(opening_valid.sum())})
 print('prepared fit/cal features only',p['id'],T,R,flush=True)
 return load_cache(cache)

def load_cache(d):
 r=read(d/'receipt.json');ensure(sha(d/'features.npy')==r['feature_sha256'] and sha(d/'labels.npz')==r['labels_sha256'],'feature cache mismatch');f=np.load(d/'features.npy',mmap_mode='r',allow_pickle=False)
 with np.load(d/'labels.npz',allow_pickle=False) as z:labels={k:np.array(z[k]) for k in z.files}
 return {'plan':r['plan'],'F':f,'receipt':r,**labels}

def normalization(es):
 # Equal trajectory weight, float64 moments without stacking large arrays.
 means=[];squares=[]
 for e in es:
  f=e['F'];n=f.shape[0]*f.shape[1];m=np.zeros(f.shape[-1]);sq=np.zeros_like(m)
  for k in range(0,len(f),64):a=np.asarray(f[k:k+64],float);m+=a.sum(axis=(0,1));sq+=np.square(a).sum(axis=(0,1))
  means.append(m/n);squares.append(sq/n)
 mean=np.mean(means,0);std=np.sqrt(np.maximum(np.mean(squares,0)-mean*mean,0));std=np.where(std>1e-5,std,1.);return mean.astype(np.float32),std.astype(np.float32)

def class_balance(es):
 pos=[]
 for e in es:
  y=e['now'];z=e['action'];op=e['opening_valid'];pos.append([np.mean(y==0),np.mean(z==0),np.mean((y==0)&(z==0)),np.mean(np.sum(z,axis=1)>0),np.mean(e['opening'][op]) if op.any() else 0.])
 prevalence=np.clip(np.mean(pos,0),1e-4,1-1e-4);w=np.stack([1./np.sqrt(1-prevalence),1./np.sqrt(prevalence)],axis=1);w/=((1-prevalence)*w[:,0]+prevalence*w[:,1])[:,None];return w.astype(float),prevalence

def init_params(prior,mean,std,seed):
 rng=np.random.default_rng(seed);a=prior['models']['x']['now']['network'];W1,W2,Wold=[np.asarray(z,np.float32) for z in a['weights']];b1,b2,bold=[np.asarray(z,np.float32) for z in a['biases']];om=np.asarray(a['mean'],np.float32);os=np.maximum(np.asarray(a['scale'],np.float32),1e-5)
 ensure(W1.shape==(485,48) and W2.shape==(48,24) and Wold.shape==(24,4),'prior width incompatible; do not silently initialize another model')
 # Masked cap/holiday positions and new domains make exact old prediction
 # transfer invalid. Bounded affine recentering is a warm-start ONLY; all
 # weights train again, old threshold and 0..3 output are not retained.
 W1=W1*np.clip(std/os,.1,4.)[:,None];b1=b1+np.clip((mean-om)/os,-4.,4.)@np.asarray(a['weights'][0],np.float32)
 vac=Wold[:,0]-Wold[:,1:].mean(axis=1);bv=bold[0]-bold[1:].mean();Wr=rng.normal(0,.03,size=(24,5)).astype(np.float32);br=np.zeros(5,np.float32)
 for j in (0,1,2):Wr[:,j]=.5*vac;br[j]=.5*bv
 Wr[:,3]=-.2*vac;br[3]=0.;Wg=rng.normal(0,.03,size=(24,3)).astype(np.float32);bg=np.zeros(3,np.float32)
 return {k:v.astype(np.float32) for k,v in dict(W1=W1,b1=b1,W2=W2.copy(),b2=b2.copy(),Wr=Wr,br=br,Wg=Wg,bg=bg).items()}

def bce_logits(z,y,weights,mask,scale):
 z=np.asarray(z,float);y=np.asarray(y,float);mask=np.asarray(mask,bool);w=np.where(y>0.5,weights[1],weights[0])*mask;d=max(1.,float(mask.sum()));loss=scale*float((w*(np.logaddexp(0.,z)-y*z)).sum())/d;grad=scale*w*(sigmoid(z)-y)/d;return loss,grad

def grad_dm(z,tlog,now,total):
 """Dirichlet-multinomial count NLL gradient (unbounded integer support)."""
 z=np.asarray(z,float);tlog=np.asarray(tlog,float);y=np.asarray(now,float);N=np.asarray(total,float);B,R=y.shape;pi=v72_softmax(z);tau=R*v72_softplus(tlog)+.05;alpha=tau[:,None]*pi
 good=integer_y(y).all(axis=1)&integer_y(N)&(np.abs(y.sum(axis=1)-N)<1e-4)&(N>0)
 N2=np.where(good,N,0.);Y=np.where(good[:,None],y,0.)
 lp=gammaln(tau)-gammaln(tau+N2)+np.sum(gammaln(alpha+Y)-gammaln(alpha),axis=1)+gammaln(N2+1)-np.sum(gammaln(Y+1),axis=1)
 factor=np.where(good,1./np.maximum(1.,N2),0.)/max(1,B)
 loss=float(-np.sum(lp*factor));da=-(digamma(tau)-digamma(tau+N2))[:,None]-(digamma(alpha+Y)-digamma(alpha));da*=factor[:,None]
 gz=tau[:,None]*pi*(da-np.sum(da*pi,axis=1,keepdims=True));gt=np.sum(da*pi,axis=1)*R*sigmoid(tlog)
 return loss,gz,gt

def loss_grad(P,x,now,action,total,opening,opmask,weights,grad=True):
 B,R,D=x.shape;z=x.reshape(-1,D).astype(np.float32);h1=np.maximum(0,z@P['W1']+P['b1']);h2=np.maximum(0,h1@P['W2']+P['b2']);H=h2.reshape(B,R,-1);rs=(h2@P['Wr']+P['br']).reshape(B,R,5);pooled=H.mean(axis=1);gs=pooled@P['Wg']+P['bg'];dr=np.zeros_like(rs,dtype=float);dg=np.zeros_like(gs,dtype=float);yy1=now==0;yy2=action==0;ys=(yy1,yy2,yy1&yy2);losses={}
 for j,name in enumerate(('now_vacancy','action_vacancy','joint_vacancy')):
  l,g=bce_logits(rs[:,:,j],ys[j],weights[j],valid_y(now)&valid_y(action),1.25 if j==2 else 1.);losses[name]=l;dr[:,:,j]=g
 l,a,b=grad_dm(rs[:,:,3],gs[:,0],now,total);losses['dm_count']=.6*l;dr[:,:,3]=.6*a;dg[:,0]=.6*b
 lrate=v72_softplus(rs[:,:,4])+1e-4;positive=integer_y(action)&(action>0);yy=np.where(positive,action-1,0.);d=max(1.,B*R);losses['future_hurdle_count']=.3*float(np.sum(np.where(positive,lrate-yy*np.log(lrate)+gammaln(yy+1),0.)))/d;dr[:,:,4]=.3*np.where(positive,(1.-yy/lrate)*sigmoid(rs[:,:,4]),0.)/d
 l,g=bce_logits(gs[:,1],np.sum(action,axis=1)>0,weights[3],valid_y(action).all(axis=1),.5);losses['building_action']=l;dg[:,1]=g
 l,g=bce_logits(gs[:,2],opening,weights[4],opmask,.5);losses['opening_within_30min']=l;dg[:,2]=g
 total_loss=sum(losses.values());ensure(math.isfinite(total_loss),'nonfinite training objective')
 if not grad:return total_loss,losses,None
 dr=dr.reshape(-1,5).astype(np.float32);dg=dg.astype(np.float32);gr={};gr['Wr']=h2.T@dr;gr['br']=dr.sum(0);gr['Wg']=pooled.T@dg;gr['bg']=dg.sum(0)
 dH=dr@P['Wr'].T+(np.repeat((dg@P['Wg'].T)[:,None,:]/R,R,axis=1)).reshape(h2.shape);dH*=h2>0;gr['W2']=h1.T@dH;gr['b2']=dH.sum(0);d1=(dH@P['W2'].T)*(h1>0);gr['W1']=z.T@d1;gr['b1']=d1.sum(0)
 # Fixed L2 weight decay on weights and numeric gradient-norm cap, not policy rule.
 for k in ('W1','W2','Wr','Wg'):gr[k]+=1e-5*P[k]
 norm=math.sqrt(sum(float(np.square(v.astype(float)).sum()) for v in gr.values()));fac=min(1.,5./max(norm,1e-12));return total_loss,losses,{k:v.astype(np.float32)*fac for k,v in gr.items()}

class Adam:
 def __init__(self,P):self.m={k:np.zeros_like(v) for k,v in P.items()};self.v={k:np.zeros_like(v) for k,v in P.items()};self.t=0
 def step(self,P,G,lr):
  self.t+=1
  for k in P:
   self.m[k]=.9*self.m[k]+.1*G[k];self.v[k]=.999*self.v[k]+.001*np.square(G[k]);P[k]-=lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-7);ensure(np.isfinite(P[k]).all(),'nonfinite update')

def batch(e,ix,mean,std):return (np.clip((np.asarray(e['F'][ix],np.float32)-mean)/std,-8.,8.),e['now'][ix],e['action'][ix],e['total'][ix],e['opening'][ix],e['opening_valid'][ix])
def fit_epochs(fit,inner,prior,epochs,seed,*,select):
 mean,std=normalization(fit);weights,prev=class_balance(fit);P=init_params(prior,mean,std,seed);opt=Adam(P);rng=np.random.default_rng(seed);history=[];best=None
 for ep in range(epochs):
  # Equal fit trajectory contribution: same number of shuffled batches per
  # trajectory; all fit cases have same exact declared timestep count.
  orders=[rng.permutation(len(e['F'])) for e in fit];work=[(j,ix[s:s+64]) for j,ix in enumerate(orders) for s in range(0,len(ix),64)];rng.shuffle(work);ll=[]
  for j,ix in work:
   l,_,gr=loss_grad(P,*batch(fit[j],ix,mean,std),weights);opt.step(P,gr,.001);ll.append(l)
  val=[]
  for e in inner:
   ls=[]
   for s in range(0,len(e['F']),64):l,_,_=loss_grad(P,*batch(e,np.arange(s,min(s+64,len(e['F']))),mean,std),weights,grad=False);ls.append(l)
   val.append(float(np.mean(ls)))
  row={'epoch':ep+1,'train_loss':float(np.mean(ll)),'inner_fit_group_loss':float(np.mean(val)) if val else None};history.append(row);print('train',row,flush=True)
  if select and (best is None or row['inner_fit_group_loss']<best[0]):best=(row['inner_fit_group_loss'],ep+1)
 return P,mean,std,{'fit_only_selection':select,'selected_epochs':best[1] if select else epochs,'epochs':history,'fit_class_prevalence':prev.tolist(),'room_head_weights':weights.tolist()}

def infer_raw(P,e,mean,std):
 rs=[];gs=[]
 for s in range(0,len(e['F']),64):
  x=np.clip((np.asarray(e['F'][s:s+64],np.float32)-mean)/std,-8.,8.);r,g=v72_forward(P,x);rs.append(r);gs.append(g)
 return np.concatenate(rs),np.concatenate(gs)

def platt(rows):
 z=np.concatenate([np.asarray(x,float).ravel() for x,_,_ in rows]);y=np.concatenate([np.asarray(y,float).ravel() for _,y,_ in rows]);w=np.concatenate([np.asarray(w,float).ravel() for _,_,w in rows]);w=w/w.sum();p=float(w@y)
 if not (0<p<1):p=(float(y.sum())+.5)/(len(y)+1);return {'a':0.,'b':float(np.log(p/(1-p))),'positive':int(y.sum()),'n':len(y),'constant_due_missing_class':True}
 def obj(ab):q=ab[0]*z+ab[1];return float(w@(np.logaddexp(0.,q)-y*q))+.001*ab[0]**2
 ans=minimize(obj,np.array([1.,0.]),method='L-BFGS-B',bounds=[(0.,10.),(-30.,30.)]);ensure(ans.success,'calibration optimizer failed');return {'a':float(ans.x[0]),'b':float(ans.x[1]),'positive':int(y.sum()),'n':len(y),'constant_due_missing_class':False}

def probability_metrics(p,y,mask):
 q=np.asarray(p)[mask];v=np.asarray(y,bool)[mask];n=len(q)
 if not n:return {'n':0,'positives':0,'brier':None,'nll':None,'AP':None}
 from sklearn.metrics import average_precision_score
 return {'n':n,'positives':int(v.sum()),'brier':float(np.mean(np.square(q-v))),'nll':float(-np.mean(np.log(np.maximum(np.where(v,q,1.-q),1e-12)))),'AP':float(average_precision_score(v,q)) if 0<v.sum()<n else None}

def calibrated_predictions(artifact,e,raw=None):
 P={k:np.asarray(v,np.float32) for k,v in artifact['params'].items()};r,g=raw if raw is not None else infer_raw(P,e,np.asarray(artifact['mean'],np.float32),np.asarray(artifact['std'],np.float32));c=artifact['calibration'];pn=v72_calibrate(r[:,:,0],c['vacant_now']);pa=v72_calibrate(r[:,:,1],c['vacant_action']);pj=v72_calibrate(r[:,:,2],c['vacant_joint']);pn=np.where(e['total'][:,None]==0,1.,pn);dm=[];mu=[]
 for t,N in enumerate(e['total']):
  if v72_valid_total(N):p,x,_,_=v72_dm_current(r[t,:,3],g[t,0],N)
  else:p=np.zeros(r.shape[1]);x=np.zeros(r.shape[1])
  dm.append(p);mu.append(x)
 dm=np.stack(dm);mu=np.stack(mu);future=(1.-pa)*(1.+v72_softplus(r[:,:,4]));score=np.minimum(np.minimum(pn,pa),np.minimum(pj,dm));calls=np.stack([v72_admission(row,N,artifact['admission_threshold'],ok) for row,N,ok in zip(score,e['total'],e['supported'])])
 return {'now':pn,'action':pa,'joint':pj,'dm':dm,'expected_now':mu,'expected_action':future,'score':score,'admit':calls,'building':v72_calibrate(g[:,1],c['building_occupied_action']),'opening':v72_calibrate(g[:,2],c['opening_within_30m'])}

def binary_metrics(c,y,scope):
 m=scope&valid_y(y);truth=y==0;ad=c&m;t=int((ad&truth).sum());f=int((ad&~truth).sum());nv=int((m&truth).sum());no=int((m&~truth).sum())
 return {'room_ticks':int(m.sum()),'actual_vacant':nv,'actual_occupied':no,'calls':t+f,'true':t,'false':f,'precision':div(t,t+f),'true_vacancy_recall':div(t,nv),'false_vacancy_rate':div(f,no)}
def runs(c,y,scope):
 b=c&scope&(y>0);prev=np.vstack([np.zeros((1,b.shape[1]),bool),b[:-1]]);n=int((b&~prev).sum());age=np.zeros(b.shape[1],int);mx=0
 for r in b:age=np.where(r,age+1,0);mx=max(mx,int(age.max()))
 return {'false_runs':n,'longest_false_run_ticks':mx}
def metrics(artifact,e,pr):
 shape=e['now'].shape;sc={'all':np.ones(shape,bool),'nonempty':np.broadcast_to(e['total'][:,None]>0,shape),'native_service':np.broadcast_to(e['service'][:,None],shape),'supported_nonempty':np.broadcast_to((e['supported']&(e['total']>0))[:,None],shape)};result={}
 for k,m in sc.items():
  n=e['now'];a=e['action'];joint=np.where((n==0)&(a==0),0.,1.);native=e['native'];ad=pr['admit']&e['service'][:,None];
  result[k]={'native_action':binary_metrics(native,a,m),'learned_action':binary_metrics(ad,a,m),'native_joint':binary_metrics(native,joint,m),'learned_joint':binary_metrics(ad,joint,m),'native_false_runs':runs(native,a,m),'learned_false_runs':runs(ad,a,m),'standalone_admission_action':binary_metrics(pr['admit'],a,m),'count_MAE_now':float(np.abs(pr['expected_now'][m]-n[m]).mean()) if m.any() else None,'count_MAE_action':float(np.abs(pr['expected_action'][m]-a[m]).mean()) if m.any() else None,'vacant_now':probability_metrics(pr['now'],n==0,m),'vacant_action':probability_metrics(pr['action'],a==0,m),'vacant_joint':probability_metrics(pr['joint'],joint==0,m),'vacant_now_dm':probability_metrics(pr['dm'],n==0,m),'novel_true_vacancies_beyond_native':int((ad&~native&m&(a==0)).sum()),'novel_false_vacancies_beyond_native':int((ad&~native&m&(a>0)).sum()),'unsupported_room_ticks':int((m&~e['supported'][:,None]).sum())}
 n=e['supported'];err=np.abs(pr['expected_now'].sum(axis=1)-e['total']);return {'id':e['plan']['id'],'split':e['plan']['split'],'rooms':shape[1],'steps':shape[0],'supported_ticks':int(n.sum()),'aggregate_max_abs_error_supported':float(err[n].max()) if n.any() else None,'scopes':result,'building_occupied_action':probability_metrics(pr['building'],e['action'].sum(axis=1)>0,np.ones(shape[0],bool)),'opening_within_30m_empty_prefix':probability_metrics(pr['opening'],e['opening']>0,e['opening_valid'])}

def calibrate(P,mean,std,cal,history,manifest,fit,seed):
 raw=[infer_raw(P,e,mean,std) for e in cal];heads={k:[] for k in V72_CALIBRATION_HEADS}
 for e,(r,g) in zip(cal,raw):
  n=e['now'];a=e['action'];w=np.full(n.shape,1./n.size);wg=np.full(len(n),1./len(n))
  for j,k,y in ((0,'vacant_now',n==0),(1,'vacant_action',a==0),(2,'vacant_joint',(n==0)&(a==0))):heads[k].append((r[:,:,j],y,w))
  heads['building_occupied_action'].append((g[:,1],a.sum(axis=1)>0,wg));v=e['opening_valid']
  if v.any():heads['opening_within_30m'].append((g[v,2],e['opening'][v],np.full(int(v.sum()),1./v.sum())))
 c={k:platt(z) if z else {'a':0.,'b':-60.,'positive':0,'n':0,'constant_due_missing_class':True} for k,z in heads.items()};artifact={'format':V72_FORMAT,'feature_width':V72_FEATURE_WIDTH,'room_features':list(ROOM_FEATURES),'global_features':list(GLOBAL_FEATURES),'params':{k:v.tolist() for k,v in P.items()},'mean':mean.tolist(),'std':std.tolist(),'calibration':c,'admission_threshold':1.0000001,'opening_deployment_enabled':False,'model_input_contract':'Exact prior 485-dimensional causal transform, mask native cap/holiday estimate; raw public schedule required, native vacancy/count/confidence absent. Current DM conditioned on observed aggregate; no fixed count support.','training_history':history,'fit_manifests':{p['plan']['id']:p['receipt']['input_hashes'] for p in fit},'cal_manifests':{p['plan']['id']:p['receipt']['input_hashes'] for p in cal},'manifest_sha256':sha(manifest),'training_reference_notebook_sha256':V71_SHA,'training_reference_scope':'initial V71/V68-equivalent factual reference only; final revised V71 requires domain-shift checks and distinct closed-loop evidence','prior_model_sha256':PRIOR_SHA,'source_hashes':{k:sha(Path(__file__).with_name(k)) for k in ('train_occupancy_v72.py','occupancy_model_v72.py','occupancy_model.py','spec.py')},'seed':seed}
 raw_scores=[];fit_false_scores=[]
 for e,z in zip(cal,raw):
  pr=calibrated_predictions(artifact,e,z);eligible=e['service'][:,None]&e['supported'][:,None];negative=(e['now']>0)|(e['action']>0);raw_scores.append(pr['score']);fit_false_scores.extend(pr['score'][eligible&negative].tolist())
 # Maximizes admissible empirically zero joint-false calls on cal under the
 # fixed min score rule. Real holdout may differ; no guarantee.
 threshold=float(np.nextafter(max(fit_false_scores),np.inf)) if fit_false_scores else 0.
 artifact['admission_threshold']=threshold;reports=[]
 for e,z in zip(cal,raw):reports.append(metrics(artifact,e,calibrated_predictions(artifact,e,z)))
 true=sum(z['scopes']['native_service']['learned_joint']['true'] for z in reports);false=sum(z['scopes']['native_service']['learned_joint']['false'] for z in reports);nfit=sum(z['scopes']['native_service']['learned_joint']['true']>0 for z in reports);qual=bool(false==0 and true>0 and nfit>=2)
 artifact['calibration_admission_summary']={'true_joint_vacancy_admissions':true,'false_joint_vacancy_admissions':false,'scenario_groups_nonzero_true':nfit,'positive_coverage_calibration_gate':qual,'threshold_frozen_on_cal_only':True,'opening_deployment_enabled':False}
 return artifact,reports

def model_sources():
 return {k:sha(Path(__file__).with_name(k)) for k in ('train_occupancy_v72.py','occupancy_model_v72.py','occupancy_model.py','spec.py')}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--feature-cache',type=Path,required=True);p.add_argument('--epochs',type=int,default=12);p.add_argument('--seed',type=int,default=731221);p.add_argument('--stage',choices=('fit','calibrate','all'),default='all');p.add_argument('--frozen-fit',type=Path);a=p.parse_args();ensure(a.epochs>=1,'invalid epochs');ensure(sha(a.prior)==PRIOR_SHA,'wrong prior model');prior=read(a.prior);fit_plan,cal_plan=approved_plans(a.manifest);a.out.mkdir(parents=True,exist_ok=False);a.feature_cache.mkdir(parents=True,exist_ok=True)
 fit=[prep_episode(a.data_root,q,a.feature_cache) for q in fit_plan]
 if a.stage in ('fit','all'):
  inner=[e for e in fit if e['plan']['id'] in INNER_IDS];sub=[e for e in fit if e['plan']['id'] not in INNER_IDS];_,_,_,select=fit_epochs(sub,inner,prior,a.epochs,a.seed,select=True);ep=select['selected_epochs'];P,mean,std,train=fit_epochs(fit,[],prior,ep,a.seed,select=False)
  history={'internal_group_selection':select,'final_all_fit':train,'inner_group_ids':sorted(INNER_IDS),'initialization':'old prior hidden layers recentered and retrained; native cap masked'}
  fitted={'format':'v72-fit-reference-un-calibrated-v1','reference_notebook_sha256':V71_SHA,'manifest_sha256':sha(a.manifest),'prior_sha256':PRIOR_SHA,'seed':a.seed,'mean':mean.tolist(),'std':std.tolist(),'params':{k:v.tolist() for k,v in P.items()},'fit_input_hashes':{e['plan']['id']:e['receipt']['input_hashes'] for e in fit},'feature_cache_hashes':{e['plan']['id']:e['receipt']['feature_sha256'] for e in fit},'source_hashes':model_sources(),'history':history,'calibration_accessed':False,'acceptance_accessed':False}
  write(a.out/'fit_model_uncalibrated.json',fitted);print('fit-only checkpoint',sha(a.out/'fit_model_uncalibrated.json'),flush=True)
  if a.stage=='fit':return
 else:
  ensure(a.frozen_fit is not None,'calibration requires frozen fit-only checkpoint');fitted=read(a.frozen_fit);ensure(fitted['format']=='v72-fit-reference-un-calibrated-v1' and fitted['manifest_sha256']==sha(a.manifest) and fitted['source_hashes']==model_sources() and fitted['prior_sha256']==PRIOR_SHA and fitted['reference_notebook_sha256']==V71_SHA and not fitted['calibration_accessed'] and not fitted['acceptance_accessed'],'frozen fit provenance mismatch')
  ensure(fitted['fit_input_hashes']=={e['plan']['id']:e['receipt']['input_hashes'] for e in fit} and fitted['feature_cache_hashes']=={e['plan']['id']:e['receipt']['feature_sha256'] for e in fit},'fit cache/data changed')
  P={k:np.asarray(v,np.float32) for k,v in fitted['params'].items()};mean=np.asarray(fitted['mean'],np.float32);std=np.asarray(fitted['std'],np.float32);history=fitted['history'];ensure(a.seed==fitted['seed'],'seed differs from frozen trained model')
 cal=[prep_episode(a.data_root,q,a.feature_cache) for q in cal_plan]
 artifact,report=calibrate(P,mean,std,cal,history,a.manifest,fit,a.seed);artifact['fit_checkpoint_sha256']=sha(a.frozen_fit if a.stage=='calibrate' else a.out/'fit_model_uncalibrated.json');write(a.out/'model.json',artifact);write(a.out/'calibration_metrics.json',report);write(a.out/'fit_receipt.json',{'model_sha256':sha(a.out/'model.json'),'cal_metrics_sha256':sha(a.out/'calibration_metrics.json'),'calibration_gate':artifact['calibration_admission_summary'],'no_acceptance_data_access':True,'source_hashes':artifact['source_hashes']});print('trained model sha',sha(a.out/'model.json'),artifact['calibration_admission_summary'],flush=True)
if __name__=='__main__':main()
