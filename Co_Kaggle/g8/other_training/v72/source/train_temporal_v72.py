"""FIT-only temporal alternative, learned gated evidence over contiguous windows.
No fixed occupant heat-pulse template. Shared room state and coherent count head.
Calibration is separate; acceptance loader intentionally absent.
"""
from __future__ import annotations
import argparse,math,sys
from pathlib import Path
import numpy as np
from scipy.special import gammaln,digamma
from sklearn.metrics import average_precision_score
import train_occupancy_v72 as T
from occupancy_model_v72 import v72_sigmoid,v72_softplus,v72_softmax,v72_dm_current,v72_admission,v72_calibrate,v72_valid_total
from occupancy_model_v72_temporal import V72TemporalAux,V72_TEMPORAL_FORMAT,V72_TEMPORAL_DIM,V72_TEMPORAL_AUX,temporal_step
MODES=('conservative_min','direct_joint');CHUNK=48

def init(prior,mean,std,seed):
 P=T.init_params(prior,mean,std,seed);r=np.random.default_rng(seed+17);H=24+V72_TEMPORAL_AUX;M=V72_TEMPORAL_DIM
 P.update(Wt=r.normal(0,.1,(H,M)).astype(np.float32),bt=np.zeros(M,np.float32),Wgate=r.normal(0,.05,(H,M)).astype(np.float32),bgate=np.full(M,1.5,np.float32),Wout=r.normal(0,.05,(M,24)).astype(np.float32));return P

def episode_arrays(e,mean,std):
 raw=np.asarray(e['F'],np.float32);x=np.clip((raw-mean)/std,-8.,8.);b=V72TemporalAux();aux=np.stack([b.step(a,z,ok) for a,z,ok in zip(raw,x,e['supported'])]);active=e['total']>0;n=len(active);k=int(active.sum())
 # Equal positive-aggregate/empty aggregate FIT objective mass when both
 # exist; every label retained. No native service/vacancy/holiday gating.
 tw=np.where(active,n/(2*k),n/(2*(n-k))).astype(float) if 0<k<n else np.ones(n,float)
 return x,aux,tw

def seq(P,x,aux,supported,state):
 rs=[];gs=[];states=[];caches=[];prev=[]
 for t in range(len(x)):
  prev.append(state);r,g,state,c=temporal_step(P,x[t],aux[t],state,bool(supported[t]));rs.append(r);gs.append(g);states.append(state);caches.append(c)
 return np.stack(rs),np.stack(gs),np.stack(states),np.stack(prev),caches,state.copy()

def wbce(z,y,weights,mask,tw,scale):
 z=np.asarray(z,float);y=np.asarray(y,float);mask=np.asarray(mask,bool);w=np.where(y>0.5,weights[1],weights[0])*mask;w=w*tw.reshape((-1,)+(1,)*(w.ndim-1));den=max(1.,float(mask.sum()));l=scale*float((w*(np.logaddexp(0.,z)-y*z)).sum())/den;g=scale*w*(v72_sigmoid(z)-y)/den;return l,g

def weighted_dm(z,tlog,y,N,tw):
 z=np.asarray(z,float);tlog=np.asarray(tlog,float);y=np.asarray(y,float);N=np.asarray(N,float);B,R=y.shape;pi=v72_softmax(z);tau=R*v72_softplus(tlog)+.05;alpha=tau[:,None]*pi
 good=T.integer_y(y).all(1)&T.integer_y(N)&(np.abs(y.sum(1)-N)<1e-4)&(N>0);N2=np.where(good,N,0.);Y=np.where(good[:,None],y,0.)
 lp=gammaln(tau)-gammaln(tau+N2)+np.sum(gammaln(alpha+Y)-gammaln(alpha),1)+gammaln(N2+1)-np.sum(gammaln(Y+1),1);factor=tw*np.where(good,1./np.maximum(1.,N2),0.)/max(1,B)
 loss=float(-np.sum(lp*factor));da=-(digamma(tau)-digamma(tau+N2))[:,None]-(digamma(alpha+Y)-digamma(alpha));da*=factor[:,None]
 dz=tau[:,None]*pi*(da-np.sum(da*pi,1,keepdims=True));dt=np.sum(da*pi,1)*R*v72_sigmoid(tlog);return loss,dz,dt

def loss_grad(P,x,aux,supported,state,now,action,total,opening,opmask,tw,weights,grad=True):
 B,R,D=x.shape;rs,gs,states,previous,cache,final=seq(P,x,aux,supported,state);dr=np.zeros_like(rs,float);dg=np.zeros_like(gs,float);losses={}
 for j,y in enumerate((now==0,action==0,(now==0)&(action==0))):l,g=wbce(rs[:,:,j],y,weights[j],T.valid_y(now)&T.valid_y(action),tw,1.25 if j==2 else 1.);losses[f'vacancy_{j}']=l;dr[:,:,j]=g
 l,a,b=weighted_dm(rs[:,:,3],gs[:,0],now,total,tw);losses['dm_count']=.6*l;dr[:,:,3]=.6*a;dg[:,0]=.6*b
 lrate=v72_softplus(rs[:,:,4])+1e-4;pos=T.integer_y(action)&(action>0);yy=np.where(pos,action-1,0.);d=max(1.,B*R);losses['hurdle_count']=.3*float(np.sum(tw[:,None]*np.where(pos,lrate-yy*np.log(lrate)+gammaln(yy+1),0.)))/d;dr[:,:,4]=.3*tw[:,None]*np.where(pos,(1.-yy/lrate)*v72_sigmoid(rs[:,:,4]),0.)/d
 l,g=wbce(gs[:,1],action.sum(1)>0,weights[3],T.valid_y(action).all(1),tw,.5);losses['building_action']=l;dg[:,1]=g
 l,g=wbce(gs[:,2],opening,weights[4],opmask,tw,.5);losses['opening']=l;dg[:,2]=g
 L=sum(losses.values());T.ensure(math.isfinite(L),'temporal objective nonfinite')
 if not grad:return L,losses,None,final,rs,gs
 h1=np.stack([c[0] for c in cache]);h2=np.stack([c[1] for c in cache]);inp=np.stack([c[2] for c in cache]);u=np.stack([c[3] for c in cache]);gate=np.stack([c[4] for c in cache]);H=np.stack([c[5] for c in cache]);flat=lambda x:x.reshape(-1,x.shape[-1]);dr=dr.astype(np.float32);dg=dg.astype(np.float32);pooled=H.mean(1);G={k:np.zeros_like(v) for k,v in P.items()}
 G['Wr']=flat(H).T@flat(dr);G['br']=dr.sum((0,1));G['Wg']=pooled.T@dg;G['bg']=dg.sum(0);dh=dr@P['Wr'].T+(dg@P['Wg'].T)[:,None,:]/R
 G['Wout']=flat(states).T@flat(dh);ds0=dh@P['Wout'].T;dnext=np.zeros_like(state);dh2=dh.copy();du_store=np.zeros_like(u);dg_store=np.zeros_like(gate)
 # Learned retention gradient through previous causal hidden state only.
 for t in range(B-1,-1,-1):
  ds=ds0[t]+dnext
  if not supported[t]:ds=np.zeros_like(ds)
  du=ds*(1.-gate[t])*(1.-u[t]**2);dgt=ds*(previous[t]-u[t])*gate[t]*(1.-gate[t]);du_store[t]=du;dg_store[t]=dgt;dnext=ds*gate[t]
  d_in=du@P['Wt'].T+dgt@P['Wgate'].T;dh2[t]+=d_in[:,:24]
 G['Wt']=flat(inp).T@flat(du_store);G['bt']=du_store.sum((0,1));G['Wgate']=flat(inp).T@flat(dg_store);G['bgate']=dg_store.sum((0,1));dh2*=h2>0;G['W2']=flat(h1).T@flat(dh2);G['b2']=dh2.sum((0,1));d1=(dh2@P['W2'].T)*(h1>0);G['W1']=flat(x).T@flat(d1);G['b1']=d1.sum((0,1))
 for k in ('W1','W2','Wr','Wg','Wt','Wgate','Wout'):G[k]+=1e-5*P[k]
 norm=math.sqrt(sum(float(np.square(v.astype(float)).sum()) for v in G.values()));fac=min(1.,5./max(norm,1e-12));return L,losses,{k:v.astype(np.float32)*fac for k,v in G.items()},final,rs,gs

def chunk_args(e,data,s,state):
 x,aux,tw=data;z=slice(s,min(s+CHUNK,len(x)));return x[z],aux[z],e['supported'][z],state,e['now'][z],e['action'][z],e['total'][z],e['opening'][z],e['opening_valid'][z],tw[z]
def raw_scores(r,g,e):
 pn=v72_sigmoid(r[:,:,0]);pa=v72_sigmoid(r[:,:,1]);pj=v72_sigmoid(r[:,:,2]);pn=np.where(e['total'][:,None]==0,1.,pn);dm=[]
 for t,N in enumerate(e['total']):dm.append(v72_dm_current(r[t,:,3],g[t,0],N)[0] if v72_valid_total(N) else np.zeros(r.shape[1]))
 return {'direct_joint':pj,'conservative_min':np.minimum(np.minimum(pn,pa),np.minimum(pj,np.stack(dm)))}
def internal_rank(scores,e):
 m=np.broadcast_to((e['total']>0)[:,None]&e['supported'][:,None],e['now'].shape);y=(e['now']==0)&(e['action']==0);out={}
 for k,z in scores.items():
  a=z[m];b=y[m];n=len(a);budget=int(np.floor(.10*n));order=np.lexsort((np.random.default_rng(731221).random(n),-a));f=int((~b[order[:budget]]).sum()) if budget else 0;out[k]={'n':n,'budget_10pct_public_nonempty':budget,'false_joint':f,'false_fraction':f/max(1,budget),'joint_AP':float(average_precision_score(b,a)) if 0<b.sum()<n else 0.}
 return out

def fit_epochs(fit,inner,prior,epochs,seed,select):
 mean,std=T.normalization(fit);weights,prev=T.class_balance(fit);P=init(prior,mean,std,seed);opt=T.Adam(P);rng=np.random.default_rng(seed);data=[episode_arrays(e,mean,std) for e in fit];valdata=[episode_arrays(e,mean,std) for e in inner];history=[];best=None
 for ep in range(epochs):
  states=[np.zeros((e['now'].shape[1],V72_TEMPORAL_DIM),np.float32) for e in fit];ll=[]
  # Interleave equal-size trajectories by chunk, preserve time order within
  # every episode; state carries, gradient truncated at chunk boundary.
  for s in range(0,max(len(e['now']) for e in fit),CHUNK):
   for j in rng.permutation(len(fit)):
    e=fit[j]
    if s>=len(e['now']):continue
    l,_,gr,states[j],_,_=loss_grad(P,*chunk_args(e,data[j],s,states[j]),weights);opt.step(P,gr,.001);ll.append(l)
  val=[];group=[]
  for e,a in zip(inner,valdata):
   state=np.zeros((e['now'].shape[1],V72_TEMPORAL_DIM),np.float32);rs=[];gs=[];llv=[]
   for s in range(0,len(e['now']),CHUNK):l,_,_,state,r,g=loss_grad(P,*chunk_args(e,a,s,state),weights,grad=False);llv.append(l);rs.append(r);gs.append(g)
   val.append(float(np.mean(llv)));group.append({'id':e['plan']['id'],'metrics':internal_rank(raw_scores(np.concatenate(rs),np.concatenate(gs),e),e)})
  row={'epoch':ep+1,'train_loss':float(np.mean(ll)),'inner_fit_group_loss':float(np.mean(val)) if val else None,'inner_rank_groups':group};history.append(row)
  if select:
   for mode in MODES:
    false=float(np.mean([x['metrics'][mode]['false_fraction'] for x in group]));ap=float(np.mean([x['metrics'][mode]['joint_AP'] for x in group]));key=(false,-ap,row['inner_fit_group_loss'],ep+1,mode!='conservative_min')
    if best is None or key<best[0]:best=(key,ep+1,mode)
   print('temporal epoch',ep+1,'train',row['train_loss'],'inner',row['inner_fit_group_loss'],'best',best[1:],best[0][:2],flush=True)
  else:print('temporal final epoch',ep+1,'train',row['train_loss'],flush=True)
 return P,mean,std,{'selected_epochs':best[1] if select else epochs,'selected_score_mode':best[2] if select else None,'selection_objective':'macro false-joint fraction at 10% public-nonempty roomtick budget, tie greater macro joint AP then loss, earlier epoch and conservative_min; FIT internal only','history':history,'fit_class_prevalence':prev.tolist(),'sequence_chunk':CHUNK,'fit_weighting':'equal aggregate-positive/empty mass within each fit trajectory, all-room labels retained; no native service/mask labels used'}

def source_hashes():return {k:T.sha(Path(__file__).with_name(k)) for k in ('train_temporal_v72.py','occupancy_model_v72_temporal.py','train_occupancy_v72.py','occupancy_model_v72.py','occupancy_model.py','spec.py')}
def infer_raw(P,e,mean,std):
 x,aux,_=episode_arrays(e,mean,std);state=np.zeros((e['now'].shape[1],V72_TEMPORAL_DIM),np.float32);rs=[];gs=[]
 for s in range(0,len(x),CHUNK):sl=slice(s,min(s+CHUNK,len(x)));r,g,_,_,_,state=seq(P,x[sl],aux[sl],e['supported'][sl],state);rs.append(r);gs.append(g)
 return np.concatenate(rs),np.concatenate(gs)

def predictions(artifact,e,raw,mode,threshold):
 a={**artifact,'admission_threshold':threshold};q=T.calibrated_predictions(a,e,raw);score=q['joint'] if mode=='direct_joint' else q['score'];q['score']=score;q['admit']=np.stack([v72_admission(row,N,threshold,ok) for row,N,ok in zip(score,e['total'],e['supported'])]);return q

def calibrate(P,mean,std,cal,fit,fitted,manifest):
 raw=[infer_raw(P,e,mean,std) for e in cal];heads={k:[] for k in T.V72_CALIBRATION_HEADS}
 for e,(r,g) in zip(cal,raw):
  n=e['now'];a=e['action'];w=np.full(n.shape,1./n.size);wg=np.full(len(n),1./len(n))
  for j,k,y in ((0,'vacant_now',n==0),(1,'vacant_action',a==0),(2,'vacant_joint',(n==0)&(a==0))):heads[k].append((r[:,:,j],y,w))
  heads['building_occupied_action'].append((g[:,1],a.sum(1)>0,wg));v=e['opening_valid']
  if v.any():heads['opening_within_30m'].append((g[v,2],e['opening'][v],np.full(int(v.sum()),1./v.sum())))
 c={k:T.platt(z) if z else {'a':0.,'b':-60.,'positive':0,'n':0,'constant_due_missing_class':True} for k,z in heads.items()};artifact={'format':V72_TEMPORAL_FORMAT,'temporal_state_dim':V72_TEMPORAL_DIM,'feature_width':T.V72_FEATURE_WIDTH,'room_features':list(T.ROOM_FEATURES),'global_features':list(T.GLOBAL_FEATURES),'params':{k:v.tolist() for k,v in P.items()},'mean':mean.tolist(),'std':std.tolist(),'calibration':c,'admission_threshold':1.0000001,'admission_score_mode':fitted['history']['internal_group_selection']['selected_score_mode'],'opening_deployment_enabled':False,'training_history':fitted['history'],'fit_manifests':{p['plan']['id']:p['receipt']['input_hashes'] for p in fit},'cal_manifests':{p['plan']['id']:p['receipt']['input_hashes'] for p in cal},'manifest_sha256':T.sha(manifest),'training_reference_notebook_sha256':T.V71_SHA,'training_reference_scope':'initial V71/V68-equivalent factual reference only; final revised V71 requires separate retraining/domain-shift evidence','prior_model_sha256':T.PRIOR_SHA,'source_hashes':source_hashes(),'seed':fitted['seed']}
 modes={};thresholds={}
 for mode in MODES:
  f=[]
  for e,z in zip(cal,raw):q=predictions(artifact,e,z,mode,1.0000001);eligible=e['service'][:,None]&e['supported'][:,None];negative=(e['now']>0)|(e['action']>0);f.extend(q['score'][eligible&negative].tolist())
  th=float(np.nextafter(max(f),np.inf)) if f else 0.;thresholds[mode]=th;rows=[T.metrics(artifact,e,predictions(artifact,e,z,mode,th)) for e,z in zip(cal,raw)];true=sum(r['scopes']['native_service']['learned_joint']['true'] for r in rows);false=sum(r['scopes']['native_service']['learned_joint']['false'] for r in rows);groups=sum(r['scopes']['native_service']['learned_joint']['true']>0 for r in rows);modes[mode]={'threshold':th,'true_joint_vacancy_admissions':true,'false_joint_vacancy_admissions':false,'scenario_groups_nonzero_true':groups,'positive_coverage_calibration_gate':bool(false==0 and true>0 and groups>=2),'rows':rows}
 chosen=artifact['admission_score_mode'];artifact['admission_threshold']=thresholds[chosen];artifact['calibration_admission_summary']={k:v for k,v in modes[chosen].items() if k!='rows'};artifact['calibration_score_mode_thresholds_diagnostic']=thresholds;artifact['opening_deployment_enabled']=False
 return artifact,modes

def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--manifest',type=Path,required=True);a.add_argument('--data-root',type=Path,required=True);a.add_argument('--prior',type=Path,required=True);a.add_argument('--feature-cache',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--epochs',type=int,default=12);a.add_argument('--seed',type=int,default=731221);a.add_argument('--stage',choices=('fit','calibrate'),required=True);a.add_argument('--frozen-fit',type=Path);x=a.parse_args();T.ensure(T.sha(x.prior)==T.PRIOR_SHA,'wrong prior');prior=T.read(x.prior);fit_plan,cal_plan=T.approved_plans(x.manifest);x.out.mkdir(parents=True,exist_ok=False);fit=[T.prep_episode(x.data_root,p,x.feature_cache) for p in fit_plan]
 if x.stage=='fit':
  inner=[e for e in fit if e['plan']['id'] in T.INNER_IDS];sub=[e for e in fit if e['plan']['id'] not in T.INNER_IDS];_,_,_,select=fit_epochs(sub,inner,prior,x.epochs,x.seed,True);P,mean,std,final=fit_epochs(fit,[],prior,select['selected_epochs'],x.seed,False);f={'format':'v72-temporal-fit-reference-uncalibrated-v1','manifest_sha256':T.sha(x.manifest),'reference_notebook_sha256':T.V71_SHA,'prior_model_sha256':T.PRIOR_SHA,'params':{k:v.tolist() for k,v in P.items()},'mean':mean.tolist(),'std':std.tolist(),'seed':x.seed,'fit_input_hashes':{e['plan']['id']:e['receipt']['input_hashes'] for e in fit},'source_hashes':source_hashes(),'history':{'internal_group_selection':select,'final_all_fit':final},'calibration_accessed':False,'acceptance_accessed':False};T.write(x.out/'fit_model_uncalibrated.json',f);print('temporal fit checkpoint',T.sha(x.out/'fit_model_uncalibrated.json'),flush=True);return
 assert x.frozen_fit is not None;f=T.read(x.frozen_fit);assert f['format']=='v72-temporal-fit-reference-uncalibrated-v1' and f['source_hashes']==source_hashes() and f['manifest_sha256']==T.sha(x.manifest) and not f['calibration_accessed'] and not f['acceptance_accessed'];assert f['fit_input_hashes']=={e['plan']['id']:e['receipt']['input_hashes'] for e in fit}
 cal=[T.prep_episode(x.data_root,p,x.feature_cache) for p in cal_plan];P={k:np.asarray(v,np.float32) for k,v in f['params'].items()};artifact,report=calibrate(P,np.asarray(f['mean'],np.float32),np.asarray(f['std'],np.float32),cal,fit,f,x.manifest);artifact['fit_checkpoint_sha256']=T.sha(x.frozen_fit);T.write(x.out/'model.json',artifact);T.write(x.out/'calibration_metrics.json',report);print('temporal calibrated model',T.sha(x.out/'model.json'),artifact['calibration_admission_summary'],flush=True)
if __name__=='__main__':main()
