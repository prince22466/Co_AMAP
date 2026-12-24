"""Train/calibrate pooled causal probabilistic room occupancy classifiers.

Reads only the predeclared train/validation/test plan. Held-out trajectories
are evaluated only after model weights, temperature, transition mix and
vacancy admission threshold are serialized. Dataset truth is label-only.
"""
import argparse,hashlib,json,math,os,time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from sklearn.neural_network import MLPClassifier
from scipy.optimize import minimize_scalar
from occupancy_model import CausalFeatures,CountEstimator,OccupancyInference,condition_counts,normalized,softmax
from spec import ROOM_FEATURES,GLOBAL_FEATURES
from event_filter import EventFeatures
from train_event import fit_event,evaluate_event
FORBIDDEN={'building_train_1/denver_7','building_train_5/phoenix_1','building_train_8/fairbanks_8',
           'building_train_4/singapore_3','building_train_8/phoenix_4','building_train_8/singapore_7',
           'building_train_5/singapore_4','building_train_8/denver_6','building_train_5/denver_3'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    path=Path(p);path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def integer_labels(y):
    y=np.asarray(y,float);finite=np.isfinite(y)
    ok=finite&(y>=0)&(np.abs(y-np.rint(y))<1e-5)
    return np.where(ok,np.rint(y),0).astype(np.int32),ok
def load_episode(data_root,plan,*,features=True):
    assert plan['scenario'] not in FORBIDDEN and plan['split'] in ('train','validation','holdout')
    d=data_root/'episodes'/plan['id'];p=d/'data.npz';receipt=d/'receipt.json'
    if not receipt.exists():raise FileNotFoundError(f'not yet verified: {plan["id"]}')
    r=json.loads(receipt.read_text())
    assert r['plan']==plan and r['steps']==plan['steps'] and r['data_sha256']==sha(p)
    assert r['notebook_sha256']=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
    assert r['headcount_normalizer']==0.0, 'Unknown aggregate encoding; explicit calibration required'
    with np.load(p,allow_pickle=False) as z:
        X=np.array(z['X'],np.float32);G=np.array(z['global_X'],np.float32)
        xv=np.array(z['X_valid'],bool);gv=np.array(z['global_valid'],bool)
        now=np.array(z['count_now'],float);future=np.array(z['count_action'],float)
        native=np.array(z['native_vacant'],bool)
        assert X.ndim==3 and X.shape[:2]==now.shape==future.shape==native.shape and G.shape==(len(X),len(GLOBAL_FEATURES))
        assert X.shape[-1]==len(ROOM_FEATURES) and xv.shape==X.shape and gv.shape==G.shape
        assert tuple(z['feature_names'].tolist())==ROOM_FEATURES and tuple(z['global_feature_names'].tolist())==GLOBAL_FEATURES
        assert len(X)==plan['steps']
        gindex=GLOBAL_FEATURES.index('headcount_gateway');total=G[:,gindex].astype(float)
        total_ok=gv[:,gindex]&np.isfinite(total)&(total>=0.)
        total=np.where(total_ok,total,np.nan)
        now_int,now_valid=integer_labels(now);future_int,future_valid=integer_labels(future)
        total_integral=total_ok&(np.abs(total-np.rint(total))<1e-5)
        aligned=total_integral&now_valid.all(axis=1)&(np.abs(now.sum(axis=1)-total)<1e-5)
        # Exact observation-count constraint must be supported by label alignment
        # on the train/calibration trajectory, never inferred from future truth.
        native_scope=(G[:,GLOBAL_FEATURES.index('schedule_now')]>.5)&total_ok&(total>0.)
        lagged=np.roll(now_int,1,axis=0);lagged[0]=0
        lagged_valid=np.roll(now_valid,1,axis=0);lagged_valid[0]=False
        lag_total=np.r_[np.nan,total[:-1]];lag_aligned=np.r_[False,aligned[:-1]]
        event_delta=np.zeros_like(now_int);event_delta[2:]=now_int[1:-1]-now_int[:-2]
        event_valid=np.zeros_like(now_valid);event_valid[2:]=now_valid[1:-1]&now_valid[:-2]
        A=[];B=[];C=[];supports=[];builder=CausalFeatures(ROOM_FEATURES,GLOBAL_FEATURES);evfeat=EventFeatures(ROOM_FEATURES,GLOBAL_FEATURES)
        if features:
            for t in range(len(X)):
                a,b=builder.one(X[t],xv[t],G[t],gv[t],reset=(t==0));A.append(a);B.append(b[0].copy());c,ok=evfeat.one(X[t],xv[t],G[t],gv[t],reset=(t==0));C.append(c);supports.append(ok)
        return {'plan':plan,'file_sha256':sha(p),'receipt_sha256':sha(receipt),'R':X.shape[1],'T':len(X),
                'x':np.stack(A) if features else None,'schedule':np.broadcast_to(np.stack(B)[:,None,:],(len(X),X.shape[1],len(B[0]))) if features else None,
                'event_x':np.stack(C) if features else None,'event_support':np.stack(supports) if features else None,'event_delta':event_delta,'event_valid':event_valid,
                'now':now_int,'future':future_int,'lagged':lagged,'lagged_valid':lagged_valid,'lag_total':lag_total,'lag_aligned':lag_aligned,
                'raw_now':now,'raw_future':future,'now_valid':now_valid,'future_valid':future_valid,
                'total':total,'aligned':aligned,'scope':native_scope,'native':native,
                'alignment':{'valid_integer_now_tick_fraction':float(now_valid.all(axis=1).mean()),
                             'valid_integer_future_tick_fraction':float(future_valid.all(axis=1).mean()),
                             'aggregate_exactly_aligned_tick_fraction':float(aligned.mean()),'ticks':len(X)}}
def plan_splits(manifest,augmentation=None,seasonal=None):
    p=json.loads(manifest.read_text());plans=[x for x in p['plans'] if x['split'] in ('train','validation','holdout')]
    if augmentation is not None:
        extra=json.loads(augmentation.read_text());allowed_train_cases={x['scenario'] for x in plans if x['split']=='train'}
        assert extra['parent_stock_manifest_sha256']==sha(manifest)
        assert all(x['split']=='train' and x['scenario'] in allowed_train_cases and x.get('provenance')=='train_only_synthetic_occupancy_assignment_real_simulator' for x in extra['plans'])
        plans+=extra['plans']
    if seasonal is not None:
        extra=json.loads(seasonal.read_text());allowed_train_cases={x['scenario'] for x in plans if x['split']=='train'}
        assert extra['parent_stock_manifest_sha256']==sha(manifest)
        assert all(x['split']=='train' and x['scenario'] in allowed_train_cases and x.get('provenance')=='extra_public_weather_window_real_simulator' and 'occupancy_assignment_override' not in x for x in extra['plans'])
        plans+=extra['plans']
    assert len({x['id'] for x in plans})==len(plans) and all(x['scenario'] not in FORBIDDEN for x in plans)
    out={k:[x for x in plans if x['split']==k] for k in ('train','validation','holdout')}
    assert all(out.values())
    layouts=lambda rows:{x['scenario'].split('/')[0] for x in rows}
    weather=lambda rows:{x['scenario'].split('/')[1] for x in rows}
    city=lambda rows:{x['scenario'].split('/')[1].rsplit('_',1)[0] for x in rows}
    assert not layouts(out['train'])&layouts(out['validation']) and not layouts(out['train']+out['validation'])&layouts(out['holdout'])
    assert not weather(out['train']+out['validation'])&weather(out['holdout'])
    assert not city(out['train']+out['validation'])&city(out['holdout'])
    return out
class TrainingBatches:
    """All valid fit samples, deterministic global shuffle, bounded memory."""
    def __init__(self,episodes,key,target,K):
        self.features=[];self.labels=[];self.indices=[];sizes=[]
        for e in episodes:
            valid=e[target+'_valid']&(e[target]<=K)
            active=np.ones(e['T'],bool) if target=='future' else ((e['lag_total']>0) if target=='lagged' else e['total']>0)
            mask=valid&active[:,None]
            if target=='now':mask &= e['aligned'][:,None]
            if target=='lagged':mask &= e['lag_aligned'][:,None]
            ix=np.flatnonzero(mask.ravel())
            if not len(ix):continue
            self.features.append(e[key]);self.labels.append(e[target].ravel());self.indices.append(ix);sizes.append(len(ix))
        self.sizes=np.array(sizes,int);self.ends=np.cumsum(sizes);self.N=int(self.ends[-1]);self.W=self.features[0].shape[-1]
        self.starts=np.r_[0,self.ends[:-1]]
        self.weights=self.N/(len(sizes)*self.sizes.astype(float))
    def batch(self,global_indices):
        g=np.asarray(global_indices,int);x=np.empty((len(g),self.W),np.float32);y=np.empty(len(g),np.int32);w=np.empty(len(g),float)
        for j,(a,b,ix) in enumerate(zip(self.starts,self.ends,self.indices)):
            m=(g>=a)&(g<b)
            if not np.any(m):continue
            row=ix[g[m]-a];z=self.features[j];r=z.shape[1]
            x[m]=z[row//r,row%r];y[m]=self.labels[j][row];w[m]=self.weights[j]
        return x,y,w
    def normalization(self):
        s=np.zeros(self.W,float);ss=np.zeros_like(s)
        for i in range(0,self.N,4096):
            x,_,_=self.batch(np.arange(i,min(self.N,i+4096)));q=x.astype(float);s+=q.sum(0);ss+=np.square(q).sum(0)
        mean=s/self.N;std=np.sqrt(np.maximum(0.,ss/self.N-mean**2))
        return mean,np.where(std>1e-5,std,1.)
def raw_logits(net,x,K):
    artifact={'network':net,'temperature':1.,'transition_mix':0.,'transition':np.tile(np.eye(K+1),(3,1,1)).tolist()}
    est=CountEstimator(artifact);shape=x.shape
    # Chunked inference avoids materializing a whole float64 trajectory.
    z=np.empty((shape[0],shape[1],K+1),float)
    for t in range(0,shape[0],32):
        batch=x[t:t+32];z[t:t+32]=est.network_logits(batch.reshape(-1,shape[-1])).reshape(len(batch),shape[1],K+1)
    return z
def nll(p,y,mask):
    if not np.any(mask):return math.inf
    q=np.take_along_axis(p,y[...,None],axis=-1)[...,0]
    return float(-np.log(np.maximum(q[mask],1e-12)).mean())
def val_mask(e,target,K):
    total=e['lag_total'] if target=='lagged' else e['total']
    return e[target+'_valid']&(e[target]<=K)&((total>0)|np.any(e['future']>0,axis=1))[:,None]
def network_mlp(train,val,key,target,K,epochs,seed):
    print(f'train {key}/{target}',flush=True)
    batches=TrainingBatches(train,key,target,K);mu,sd=batches.normalization();rng=np.random.default_rng(seed)
    mean32=mu.astype(np.float32);scale32=sd.astype(np.float32)
    def standardize(x):
        x-=mean32;x/=scale32;np.clip(x,-8.,8.,out=x);return x
    xcheck,_,_=batches.batch(np.arange(min(32,batches.N)));xcheck=standardize(xcheck)
    model=MLPClassifier(hidden_layer_sizes=(48,24),activation='relu',solver='adam',alpha=1e-4,batch_size=1024,learning_rate_init=.002,random_state=seed,max_iter=1,shuffle=True)
    best=None;history=[]
    for epoch in range(epochs):
        order=rng.permutation(batches.N)
        for start in range(0,batches.N,16384):
            x,y,w=batches.batch(order[start:start+16384]);x=standardize(x)
            model.partial_fit(x,y,sample_weight=w,classes=np.arange(K+1))
        net={'classes':model.classes_.astype(int).tolist(),'mean':mu.tolist(),'scale':sd.tolist(),'weights':[a.tolist() for a in model.coefs_],'biases':[a.tolist() for a in model.intercepts_]}
        # Validation by whole trajectories, not random timesteps/rooms.
        score=float(np.mean([nll(softmax(raw_logits(net,e[key],K)),np.minimum(e[target],K),val_mask(e,target,K)) for e in val]))
        # Check exact exported NumPy network against sklearn on this epoch
        # without inverse-standardizing clipped training data.
        q=xcheck;p=model.predict_proba(q)
        h=q.astype(float)
        for W,b in zip(net['weights'][:-1],net['biases'][:-1]):h=np.maximum(0.,h@np.asarray(W)+np.asarray(b))
        z=h@np.asarray(net['weights'][-1])+np.asarray(net['biases'][-1]);z=np.column_stack([np.zeros(len(z)),z[:,0]]) if z.shape[1]==1 and len(net['classes'])==2 else z
        if not np.allclose(p,softmax(z),atol=2e-6,rtol=2e-6):raise ArithmeticError('Portable export mismatch')
        history.append(score)
        if best is None or score<best[0]:best=(score,net,epoch+1)
        print(f'{key}/{target}: epoch={epoch+1} calibration_nll={score:.6f}',flush=True)
    print(f'{key}/{target}: selected epoch {best[2]}',flush=True)
    return best[1],{'epochs':epochs,'selected_epoch':best[2],'calibration_nll_history':history,'training_examples':batches.N,'feature_dim':batches.W,'architecture':[batches.W,48,24,K+1]}
def transition_model(train,K):
    counts=np.full((3,K+1,K+1),.5)
    for e in train:
        for t in range(1,e['T']):
            if not (e['aligned'][t] and e['aligned'][t-1]):continue
            i=0 if e['total'][t]<e['total'][t-1] else 2 if e['total'][t]>e['total'][t-1] else 1
            prev=e['now'][t-1];now=e['now'][t]
            valid=(prev<=K)&(now<=K)&e['now_valid'][t-1]&e['now_valid'][t]
            np.add.at(counts[i],(prev[valid],now[valid]),1.)
    return (counts/counts.sum(axis=-1,keepdims=True)).tolist()
def logits_for(net,episodes,key,K):
    return [raw_logits(net,e[key],K) for e in episodes]
def future_scores(logits,episodes,temp,K):
    p=[softmax(z/temp) for z in logits];score=float(np.mean([nll(x,np.minimum(e['future'],K),val_mask(e,'future',K)) for x,e in zip(p,episodes)]))
    return score,p
def now_scores(net,logits,episodes,temp,mix,trans,K):
    artifact={'network':net,'temperature':temp,'transition_mix':mix,'transition':trans}
    out=[];flags=[]
    for e,z in zip(episodes,logits):
        est=CountEstimator(artifact);p=[];f=[]
        for t in range(e['T']):
            q,ok=est.step_from_logits(z[t],e['total'][t],reset=t==0);p.append(q);f.append(ok)
        out.append(np.asarray(p));flags.append(np.asarray(f,bool))
    score=float(np.mean([nll(x,np.minimum(e['now'],K),val_mask(e,'now',K)) for x,e in zip(out,episodes)]))
    return score,out,flags
def calibration(net,fn,episodes,key,target,trans,K):
    logits=logits_for(net,episodes,key,K)
    raw=lambda t:float(np.mean([nll(softmax(z/t),np.minimum(e[target],K),val_mask(e,target,K)) for z,e in zip(logits,episodes)]))
    rawT=float(minimize_scalar(raw,bounds=(.35,4.),method='bounded').x)
    if target=='future':
        score,post=future_scores(logits,episodes,rawT,K)
        return {'network':net,'temperature':rawT,'transition_mix':0.,'transition':trans,'validation_nll':score},post,None
    if target=='lagged':
        best=None
        for temp in sorted(set([1.,rawT,max(.35,rawT*.8),min(4.,rawT*1.25)])):
            post=[]
            for e,z in zip(episodes,logits):
                p=softmax(z/temp);q=[]
                for t in range(e['T']):
                    c=condition_counts(p[t],e['lag_total'][t]);q.append(c if c is not None else p[t])
                post.append(np.stack(q))
            score=float(np.mean([nll(q,np.minimum(e['lagged'],K),val_mask(e,'lagged',K)) for q,e in zip(post,episodes)]))
            if best is None or score<best[0]:best=(score,temp,post)
        score,temp,post=best
        return {'network':net,'temperature':temp,'transition_mix':0.,'transition':trans,'validation_nll':score},post,None
    best=None
    for temp in sorted(set([1.,rawT,max(.35,rawT*.80),min(4.,rawT*1.25)])):
        for mix in (0.,.3,.6):
            score,post,flags=now_scores(net,logits,episodes,temp,mix,trans,K)
            if best is None or score<best[0]:best=(score,temp,mix,post,flags)
            print(f'calibration {key}/now T={temp:.4f} mix={mix:.2f} NLL={score:.6f}',flush=True)
    score,temp,mix,post,flags=best
    return {'network':net,'temperature':temp,'transition_mix':mix,'transition':trans,'validation_nll':score,'unconditioned_temperature':rawT},post,flags
def binary_metrics(prob,truth,flag):
    truth=np.asarray(truth,bool);prob=np.asarray(prob,float);flag=np.asarray(flag,bool)
    empty=int(truth.sum());occupied=int((~truth).sum());called=int(flag.sum());false=int((flag&~truth).sum())
    bins=np.minimum(9,np.maximum(0,(10*prob).astype(int)));ece=0.
    for i in range(10):
        m=bins==i
        if m.any():ece+=m.mean()*abs(float(prob[m].mean()-truth[m].mean()))
    return {'decisions':len(truth),'actual_vacant':empty,'actual_occupied':occupied,'called_vacant':called,
            'true_vacant_admitted':called-false,'abstained':len(truth)-called,'false_vacant_occupied':false,'false_vacancy_rate':false/max(1,occupied),'vacancy_precision':(called-false)/called if called else None,
            'vacancy_recall':(called-false)/max(1,empty),'decision_coverage':called/max(1,len(truth)),'vacancy_brier':float(np.mean((prob-truth)**2)),
            'vacancy_logloss':float(-np.mean(np.log(np.maximum(np.where(truth,prob,1.-prob),1e-12)))),'vacancy_ECE10':ece}
def admission_metrics(score,truth,flag):
    # min(p_now,p_action) is an admission score, not a calibrated joint
    # probability. Proper scores are reported for each count head separately.
    r=binary_metrics(score,truth,flag)
    for key in ('vacancy_brier','vacancy_logloss','vacancy_ECE10'):r.pop(key)
    return r

def coverage_calibration(episodes,now,future):
    scores=[];native=[]
    for e,n,f in zip(episodes,now,future):
        m=e['scope'][:,None]&e['future_valid']
        scores.append(np.minimum(n[...,0],f[...,0])[m]);native.append(e['native'][m])
    s=np.concatenate(scores);b=np.concatenate(native);k=int(b.sum())
    if not k:return 1.0000001
    return float(np.partition(s,len(s)-k)[len(s)-k])
def matched_coverage(score,truth,k,seed=786721):
    # Diagnostic ranking at exactly the number of native calls, NOT a new
    # deployment threshold. Fixed, label-free random tie ordering.
    s=np.asarray(score,float);y=np.asarray(truth,bool);assert 0<=k<=len(s)
    rng=np.random.default_rng(seed);ties=rng.random(len(s));idx=np.lexsort((ties,-s))
    f=np.zeros(len(s),bool);f[idx[:k]]=True
    return admission_metrics(s,y,f)
def threshold_from_cal(episodes,now,future,only_native=False):
    # Conservative operating point: maximize certified calibration coverage
    # subject to zero observed false-vacancy decisions. This is an empirical
    # safety criterion, not a guarantee of zero risk on an unseen building.
    scores=[];truth=[];native=[]
    for e,n,f in zip(episodes,now,future):
        m=e['scope'][:,None]&e['future_valid']
        scores.append(np.minimum(n[...,0],f[...,0])[m]);truth.append((e['future']==0)[m]);native.append(e['native'][m])
    s=np.concatenate(scores);y=np.concatenate(truth);b=np.concatenate(native);bm=binary_metrics(b.astype(float),y,b)
    nfalse=0;prec=1.
    eligible=b if only_native else np.ones_like(b)
    idx=np.argsort(-s,kind='stable');v=s[idx];valid=eligible[idx];call=np.cumsum(valid);false=np.cumsum(valid&~y[idx])
    best=None
    for i in np.flatnonzero(np.r_[v[:-1]!=v[1:],True]):
        if call[i]>0 and false[i]<=nfalse and (call[i]-false[i])/call[i]>=prec:
            if best is None or call[i]>best[0]:best=(int(call[i]),float(v[i]))
    t=best[1] if best else 1.0000001
    flags=(s>=t)&eligible
    return float(t),{'native':bm,'selected':admission_metrics(s,y,flags),'mode':'native_intersection' if only_native else 'model_only','criterion':'zero observed false vacancy on held-out calibration'}
def count_metrics(p,e,target,K):
    valid=e[target+'_valid']&(e[target]<=K)&e['scope'][:,None];y=np.minimum(e[target],K)
    if not np.any(valid):return None
    est=p@np.arange(K+1)
    bm=binary_metrics(p[...,0][valid],(y==0)[valid],p[...,0][valid]>=.5)
    return {'count_MAE':float(np.mean(np.abs(est[valid]-y[valid]))),'count_NLL':nll(p,y,valid),**bm}
def event_strata(e,p,threshold,K):
    y=e['now'];valid=e['scope'][:,None]&e['now_valid']&(y<=K)
    event=np.zeros_like(y,bool);event[1:]=e['now_valid'][1:]&e['now_valid'][:-1]&(y[1:]!=y[:-1])
    lag1=np.zeros_like(event);lag1[1:]=event[:-1]
    lag23=np.zeros_like(event);lag23[2:]|=event[:-2];lag23[3:]|=event[:-3]
    strata={'same_tick_change':event,'one_tick_after_change':~event&lag1,
            'two_three_ticks_after_change':~event&~lag1&lag23,'stable_four_or_more_ticks':~event&~lag1&~lag23}
    out={};rate=p@np.arange(K+1)
    for k,m in strata.items():
        m=m&valid
        if not m.any():out[k]={'room_ticks':0};continue
        bm=binary_metrics(p[...,0][m],(y==0)[m],p[...,0][m]>=threshold)
        out[k]={'count_MAE':float(np.mean(np.abs(rate[m]-y[m]))),'count_NLL':nll(p,np.minimum(y,K),m),**bm}
    return out
def false_vacancy_runs(pred,truth,scope):
    bad=np.asarray(pred,bool)&~np.asarray(truth,bool)&np.asarray(scope,bool)
    if bad.ndim!=2:raise ValueError('expect time by room')
    prev=np.vstack([np.zeros((1,bad.shape[1]),bool),bad[:-1]])
    starts=int(np.sum(bad&~prev));run=np.zeros(bad.shape[1],int);long=0
    for b in bad:
        run=np.where(b,run+1,0);long=max(long,int(run.max()))
    return {'distinct_false_vacancy_runs':starts,'longest_false_vacancy_room_ticks':long}
def full_metrics(episodes,p_now,p_future,flags,threshold,threshold_intersect,K,coverage_threshold=None):
    out=[]
    for j,(e,q0,q1) in enumerate(zip(episodes,p_now,p_future)):
        mask=e['scope'][:,None]&e['future_valid']
        score=np.minimum(q0[...,0],q1[...,0]);truth=(e['future']==0)
        model=score>=threshold;intersect=(score>=threshold_intersect)&e['native']
        current_valid=e['scope'][:,None]&e['now_valid']
        out.append({'scenario':e['plan']['scenario'],'split':e['plan']['split'],'rooms':e['R'],'steps':e['T'],'alignment':e['alignment'],
            'conditioned_step_fraction':float(flags[j].mean()),
            'count_now':count_metrics(q0,e,'now',K),'count_action':count_metrics(q1,e,'future',K),
            'count_now_event_strata':event_strata(e,q0,threshold,K),
            'native_action':binary_metrics(e['native'][mask].astype(float),truth[mask],e['native'][mask]),
            'native_now':binary_metrics(e['native'][current_valid].astype(float),(e['now']==0)[current_valid],e['native'][current_valid]),
            'model_action':admission_metrics(score[mask],truth[mask],model[mask]),
            'equal_native_coverage_ranking':matched_coverage(score[mask],truth[mask],int(e['native'][mask].sum())),
            'frozen_calibration_coverage_threshold':coverage_threshold,
            'at_frozen_calibration_coverage':admission_metrics(score[mask],truth[mask],score[mask]>=coverage_threshold) if coverage_threshold is not None else None,
            'native_intersection_action':admission_metrics(score[mask],truth[mask],intersect[mask]),
            'false_vacancy_runs':{'native':false_vacancy_runs(e['native'],truth,mask),'model_only':false_vacancy_runs(model,truth,mask),'native_intersection':false_vacancy_runs(intersect,truth,mask)},
            'aggregate_count_max_error_when_conditioned':float(np.max(np.abs((q0@np.arange(K+1)).sum(axis=1)-e['total'])[flags[j]])) if flags[j].any() else None})
    return out
def propagated_lagged(post,episodes,trans):
    A=np.asarray(trans,float);out=[];flags=[]
    for e,pr in zip(episodes,post):
        rr=[];ff=[]
        for t in range(e['T']):
            d=e['total'][t]-e['lag_total'][t]
            di=0 if d<-.5 else 2 if d>.5 else 1
            q=condition_counts(pr[t]@A[di],e['total'][t]) if math.isfinite(float(e['lag_total'][t])) else None
            rr.append(q if q is not None else pr[t]);ff.append(q is not None)
        out.append(np.asarray(rr));flags.append(np.asarray(ff,bool))
    return out,flags
def combine_now(direct,lag,flags,beta):
    return [np.where(f[:,None,None],(1.-beta)*a+beta*b,a) for a,b,f in zip(direct,lag,flags)]
def evaluate_model(art,episodes,key,K):
    net0=art['now'];net1=art['future'];z0=logits_for(net0['network'],episodes,key,K);z1=logits_for(net1['network'],episodes,key,K)
    _,p0,flags=now_scores(net0['network'],z0,episodes,net0['temperature'],net0['transition_mix'],net0['transition'],K)
    _,p1=future_scores(z1,episodes,net1['temperature'],K)
    if 'lagged' in art and art['lagged_mix']>0:
        q=art['lagged'];lp=[]
        for e,z in zip(episodes,logits_for(q['network'],episodes,key,K)):
            raw=softmax(z/q['temperature']);rows=[]
            for t in range(e['T']):
                c=condition_counts(raw[t],e['lag_total'][t]);rows.append(c if c is not None else raw[t])
            lp.append(np.stack(rows))
        lag,lf=propagated_lagged(lp,episodes,net0['transition'])
        p0=combine_now(p0,lag,lf,art['lagged_mix'])
    return p0,p1,flags
def persistence_baseline(episodes,trans,K):
    p0=[];p1=[];flags=[]
    A=np.asarray(trans,float)
    for e in episodes:
        prev=None;prevt=None;out=[];future=[];ff=[]
        for t,x in enumerate(e['total']):
            if prev is None: q=np.full((e['R'],K+1),1./(K+1))
            else:
                d=x-prevt if math.isfinite(float(x)) and prevt is not None else 0.
                idx=0 if d<-.5 else 2 if d>.5 else 1
                q=prev@A[idx]
            c=condition_counts(q,x);ok=c is not None;c=c if ok else normalized(q)
            out.append(c);ff.append(ok);future.append(c.copy())
            prev=c;prevt=x if math.isfinite(float(x)) else None
        p0.append(np.stack(out));p1.append(np.stack(future));flags.append(np.asarray(ff,bool))
    return p0,p1,flags
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--data',type=Path,required=True);a.add_argument('--manifest',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--augmentation',type=Path);a.add_argument('--seasonal',type=Path);a.add_argument('--skip-heldout',action='store_true',default=True,help='Training always excludes heldout; use separate frozen evaluator.');a.add_argument('--epochs',type=int,default=10);a.add_argument('--seed',type=int,default=84073);a.add_argument('--pilot',action='store_true',help='Only completed train/validation cases; never reads held-out labels or claims holdout score.');args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);plans=plan_splits(args.manifest,args.augmentation,args.seasonal)
    if args.pilot:
        plans={k:[p for p in seq if (args.data/'episodes'/p['id']/'receipt.json').exists()] for k,seq in plans.items()}
        plans['holdout']=[]
        assert plans['train'] and plans['validation']
    if args.skip_heldout:plans['holdout']=[]
    train=[load_episode(args.data,x) for x in plans['train']];val=[load_episode(args.data,x) for x in plans['validation']]
    # Reject training claims of exact aggregate if observed labels do not align.
    # For evaluation, the runtime also declines conditioning noninteger totals.
    if min(e['alignment']['aggregate_exactly_aligned_tick_fraction'] for e in train+val)<.999:
        raise ValueError('Aggregate labels not reliably aligned; train state model and conditioning separately')
    K=max(int(e[k][e[k+'_valid']].max()) for e in train for k in ('now','future'))
    if K<1 or K>8:raise ValueError(f'Unsupported observed training count range {K}')
    trans=transition_model(train,K);art={}
    for key in ('x','schedule'):
        models={};post={}
        for target in (('now','future','lagged') if key=='x' else ('now','future')):
            net,history=network_mlp(train,val,key,target,K,args.epochs,args.seed+(target=='future'))
            calibrated,probs,flags=calibration(net,None,val,key,target,trans,K)
            calibrated['training']=history;models[target]=calibrated;post[target]=probs
        if 'lagged' in models:
            lag,lf=propagated_lagged(post['lagged'],val,trans);best=None
            for beta in (0.,.25,.5,.75,1.):
                z=combine_now(post['now'],lag,lf,beta)
                q=float(np.mean([nll(p,np.minimum(e['now'],K),val_mask(e,'now',K)) for p,e in zip(z,val)]))
                if best is None or q<best[0]:best=(q,beta,z)
            models['lagged_mix']=best[1];models['lagged_blend_validation_nll']=best[0];post['now']=best[2]
        t,admission=threshold_from_cal(val,post['now'],post['future'])
        ti,admission_i=threshold_from_cal(val,post['now'],post['future'],True)
        models.update(threshold=t,native_intersection_threshold=ti,coverage_threshold=coverage_calibration(val,post['now'],post['future']),calibration_admission=admission,calibration_native_intersection=admission_i)
        art[key]=models
        # Freeze the candidate threshold from calibration before test data loading.
    _,direct_future_cal,_=evaluate_model(art['x'],val,'x',K)
    event,p0,p1,flags=fit_event(train,val,trans,K,args.epochs,args.seed+19,art['x']['future'],direct_future_cal)
    t,adm=threshold_from_cal(val,p0,p1);ti,admi=threshold_from_cal(val,p0,p1,True)
    event.update(threshold=t,native_intersection_threshold=ti,coverage_threshold=coverage_calibration(val,p0,p1),calibration_admission=adm,calibration_native_intersection=admi)
    art['event']=event
    pcal0,pcal1,_=persistence_baseline(val,trans,K)
    pt,padm=threshold_from_cal(val,pcal0,pcal1);pti,padmi=threshold_from_cal(val,pcal0,pcal1,True);pcov=coverage_calibration(val,pcal0,pcal1)
    retained={k:v['calibration_native_intersection']['selected']['true_vacant_admitted'] for k,v in art.items()}
    retained['persistence']=padmi['selected']['true_vacant_admitted']
    preferred=max(('x','event'),key=lambda k:(retained[k],k=='event'))
    learned_advantage=retained[preferred]>max(retained['schedule'],retained['persistence'])
    model={'format':'causal-room-count-probability-v1','pilot':args.pilot,'augmentation':args.augmentation is not None,'seasonal':args.seasonal is not None,'seed':args.seed,'artifact_count_max':K,
           'room_features':list(ROOM_FEATURES),'global_features':list(GLOBAL_FEATURES),'models':art,
           'persistence':{'transition':trans,'threshold':pt,'native_intersection_threshold':pti,'coverage_threshold':pcov,'calibration_admission':padm,'calibration_native_intersection':padmi},
           'preferred_learned_family':preferred,'beats_schedule_and_persistence_calibration_coverage':learned_advantage,'calibration_retained_true_vacancies':retained,
           'source_hashes':{k:sha(Path(__file__).with_name(k)) for k in ('train.py','occupancy_model.py','spec.py','features.py','event_filter.py','train_event.py')},'stock_manifest_sha256':sha(args.manifest),'augmentation_manifest_sha256':sha(args.augmentation) if args.augmentation else None,'seasonal_manifest_sha256':sha(args.seasonal) if args.seasonal else None,
           'train_plan':[x['plan'] for x in train],'calibration_plan':[x['plan'] for x in val],
           'data_hashes':{e['plan']['id']:{'npz':e['file_sha256'],'receipt':e['receipt_sha256']} for e in train+val}}
    frozen=args.out/'model.json';write(frozen,model);frozen_sha=sha(frozen)
    # No heldout file is opened until this exact artifact (including thresholds) exists.
    test=[load_episode(args.data,x) for x in plans['holdout']]
    all_eval=val+test;results={}
    for key,m in art.items():
        if key=='event':
            _,df,_=evaluate_model(art['x'],all_eval,'x',K);p0,p1,flags=evaluate_event(m,all_eval,K,direct_future=df)
        else:p0,p1,flags=evaluate_model(m,all_eval,key,K)
        results[key]=full_metrics(all_eval,p0,p1,flags,m['threshold'],m['native_intersection_threshold'],K,m['coverage_threshold'])
    p0,p1,flags=persistence_baseline(all_eval,trans,K);t=pt;ti=pti
    results['persistence']=full_metrics(all_eval,p0,p1,flags,t,ti,K,pcov)
    assert sha(frozen)==frozen_sha
    # Scope is positive publicly observed headcount and native service schedule.
    # Count-action targets correspond to later reward intervals; no future sum enforced.
    report={'scope':'development occupancy models; previously unseen layout/weather test only, not V70 controller acceptance','pilot':args.pilot,'model_sha256':frozen_sha,
            'train_scenarios':[x['plan']['scenario'] for x in train],'calibration_scenarios':[x['plan']['scenario'] for x in val],
            'test_scenarios':[x['plan']['scenario'] for x in test],'test_hashes':{e['plan']['id']:{'npz':e['file_sha256'],'receipt':e['receipt_sha256']} for e in test},
            'metrics':results,'count_support':[0,K],
            'persistence_threshold':t,'persistence_native_intersection_threshold':ti,
            'calibration_thresholds':{k:{'model_only':x['threshold'],'native_intersection':x['native_intersection_threshold']} for k,x in art.items()}}
    write(args.out/'metrics.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
