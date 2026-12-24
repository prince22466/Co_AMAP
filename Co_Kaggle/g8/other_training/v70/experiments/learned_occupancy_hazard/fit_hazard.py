"""Fit-only native-conditioned rare-event hazard; never opens test trajectories."""
import argparse,hashlib,json,math,os,sys
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from scipy.special import expit
from scipy.optimize import minimize
from hazard_features import FEATURES,HazardFeatures
C_GRID=(.01,.1,1.)
RETENTION=(.90,.70,.50)
TIE_SEED=641877
APPROVED_TEST_SHA='d447ff8dacd1599d6b28598a08a9f2c8aa55bed32072de8c8661ab63df1d1535'
PRIOR_SHA='bb82cfd9956942d0692a2389875de63f988e31d766d3320730550ca08400dcaa'
FIT_ALLOWED={'building_train_1/fairbanks_1','building_train_2/fairbanks_2','building_train_1/phoenix_5','building_train_2/phoenix_6'}
CAL_ALLOWED={'building_train_4/fairbanks_4','building_train_4/phoenix_8'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def plans(data,h2=None):
    raw=[]
    for f in ('manifest.json','manifest_augmentation.json','manifest_seasonal.json'):
        raw.extend(p for p in json.loads((data/f).read_text())['plans'] if p['split'] in ('train','validation'))
    fit=[p for p in raw if p['split']=='train'];cal=[p for p in raw if p['split']=='validation']
    assert len(fit)==12 and len(cal)==2
    assert {p['scenario'] for p in fit}==FIT_ALLOWED and {p['scenario'] for p in cal}==CAL_ALLOWED
    if h2 is not None:
        assert sha(h2)=='efd7a48ca4f41d04b30e550c9bbc1a5062e80cef4850778b29f485fea5f2610e'
        add=json.loads(h2.read_text())['plans'];assert len(add)==4 and all(x['split']=='train' and x['scenario'] in FIT_ALLOWED and x['provenance']=='H2_actual_simulator_policy_shift_matched_fit_only' for x in add)
        for q in add:
            ref=next(p for p in fit if p['id']==q['original_matched_group_id'])
            assert q['reference_plan']==ref and q['scenario']==ref['scenario'] and q['seed']==ref['seed'] and q['start']==ref['start'] and q['steps']==576
        fit+=add
    return fit,cal
def run_weights(mask,truth):
    """Equal mass per contiguous correct/false native-proposal run."""
    N,R=mask.shape;out=np.zeros(mask.shape,float)
    for j in range(R):
        t=0
        while t<N:
            if not mask[t,j]:t+=1;continue
            u=t+1;v=bool(truth[t,j])
            while u<N and mask[u,j] and bool(truth[u,j])==v:u+=1
            out[t:u,j]=1./(u-t);t=u
    return out[mask]
def group_id(plan):
    return plan.get('original_matched_group_id',plan['id'])
def episode(data,plan,prior,with_prior,h2_root=None):
    matched=plan.get('provenance')=='H2_actual_simulator_policy_shift_matched_fit_only'
    exact_duplicate=False
    if matched:
        assert h2_root is not None
        d=h2_root/'episodes'/plan['id']
    else:d=data/'episodes'/plan['id']
    r=json.loads((d/'receipt.json').read_text());assert r['plan']==plan and sha(d/'data.npz')==r['data_sha256']
    if matched:
        assert r['registered_h2_manifest_sha256']=='efd7a48ca4f41d04b30e550c9bbc1a5062e80cef4850778b29f485fea5f2610e'
        assert r['original_matched_group_id']==plan['original_matched_group_id'] and r['all_576_room_and_reward_labels_timestamps_exactly_equal'] is True
        assert r['notebook_sha256']==plan['notebook_sha256'] and sha(d/'config.gin')==plan['reference_config_sha256']
        ref=data/'episodes'/plan['original_matched_group_id'];assert sha(ref/'data.npz')==plan['reference_data_sha256'] and sha(ref/'receipt.json')==plan['reference_receipt_sha256']
        with np.load(d/'data.npz',allow_pickle=False) as a,np.load(ref/'data.npz',allow_pickle=False) as b:
            for k in ('count_now','count_action','decision_time','label_start','label_end','action_label_start','action_label_end'):
                assert np.array_equal(a[k],b[k][:576]),(plan['id'],k)
            assert np.array_equal(a['room_names'],b['room_names'])
            # Identity, not controller score or label quality, decides whether
            # this matched view contains any new causal predictor observations.
            exact_duplicate=True
            for key in ('X','global_X','X_valid','global_valid','native_vacant','native_counts','native_confidence','native_low','native_high','action_sha'):
                x=a[key];y=b[key][:576]
                same=np.array_equal(x,y,equal_nan=True) if x.dtype.kind in 'fc' else np.array_equal(x,y)
                exact_duplicate=exact_duplicate and bool(same)
    with np.load(d/'data.npz',allow_pickle=False) as z:
        X=np.array(z['X'],np.float32);G=np.array(z['global_X'],np.float32)
        proposal=np.array(z['native_vacant'],bool);counts=np.array(z['native_counts'],float);conf=np.array(z['native_confidence'],float)
        now=np.array(z['count_now'],float);action=np.array(z['count_action'],float)
        names=z['feature_names'].tolist();gname=z['global_feature_names'].tolist()
    assert len(X)==plan['steps'] and X.shape[:2]==proposal.shape==counts.shape==conf.shape==action.shape
    total=G[:,gname.index('headcount_gateway')];schedule=G[:,gname.index('schedule_now')]>0.5
    assert np.isfinite(total).all() and np.allclose(now.sum(axis=1),total,atol=1e-5)
    assert np.all(np.abs(now-np.rint(now))<1e-5) and np.all(np.abs(action-np.rint(action))<1e-5)
    mask=proposal&((total>0)&schedule)[:,None];truth=action>0
    ext=HazardFeatures(names,gname);A=[];B={}
    if with_prior:
        from occupancy_model import CausalFeatures,OccupancyInference
        f=CausalFeatures(names,gname);m=OccupancyInference(prior['models']['x'])
    for t in range(len(X)):
        a,b=ext.one(X[t],G[t],mask[t],counts[t],conf[t],reset=t==0)
        if with_prior:
            q,_=f.one(X[t],np.isfinite(X[t]),G[t],np.isfinite(G[t]),reset=t==0)
            qn,qf,ok=m.step(q,total[t],reset=t==0);b['frozen_occupancy_prior']=1.-np.minimum(qn[:,0],qf[:,0]) if ok else np.ones(len(a))
        if mask[t].any():
            A.append(a[mask[t]])
            for k,v in b.items():B.setdefault(k,[]).append(v[mask[t]])
    x=np.concatenate(A) if A else np.empty((0,2*len(FEATURES)),np.float32)
    y=truth[mask];w=run_weights(mask,truth)
    scores={k:np.concatenate(v) for k,v in B.items()}
    scores['random']=np.random.default_rng(TIE_SEED).random(len(y))
    return {'plan':plan,'group':group_id(plan),'T':len(X),'R':X.shape[1],'mask':mask,'y':y.astype(int),'X':x,'run_w':w,'baselines':scores,
            'data_sha256':r['data_sha256'],'receipt_sha256':sha(d/'receipt.json'),'exact_duplicate_matched_view':exact_duplicate}
def proposal_multiplicity(views):
    """Same original room/tick labels count once across matched policy views.
    Matched references have verified room order and start/seed/timestamps.
    """
    assert views and len({e['R'] for e in views})==1
    count=np.zeros((max(e['T'] for e in views),views[0]['R']),int)
    for e in views:count[:e['T']]+=e['mask']
    return [count[:e['T']][e['mask']].astype(float) for e in views]
def combine(episodes):
    valid=[e for e in episodes if len(e['y'])]
    groups={}
    for e in valid:groups.setdefault(e['group'],[]).append(e)
    X=[];Y=[];W=[]
    for g,es in groups.items():
        mult=proposal_multiplicity(es)
        ww=[e['run_w']/np.maximum(1.,m) for e,m in zip(es,mult)];total=sum(w.sum() for w in ww)
        for e,w in zip(es,ww):
            X.append(e['X']);Y.append(e['y']);W.append(w/total)
    x=np.concatenate(X);y=np.concatenate(Y);w=np.concatenate(W)
    cnt=np.bincount(y,weights=w,minlength=2)+1e-8
    w*=1./np.sqrt(cnt[y]);w*=len(w)/w.sum()
    return x,y,w
def train(episodes,C):
    x,y,w=combine(episodes)
    if len(np.unique(y))<2:raise ValueError('fit fold lacks both classes')
    mean=x.mean(axis=0,dtype=np.float64);std=np.std(x,dtype=np.float64,axis=0);std=np.where(std>1e-5,std,1.)
    a=np.clip((x-mean)/std,-8.,8.)
    model=LogisticRegression(penalty='l2',C=C,solver='lbfgs',max_iter=500,tol=1e-7,random_state=3187)
    model.fit(a,y,sample_weight=w)
    out={'mean':mean.tolist(),'std':std.tolist(),'coef':model.coef_[0].tolist(),'intercept':float(model.intercept_[0]),
         'C':C,'training_candidates':len(y),'training_false_candidates':int(y.sum()),'solver_iterations':int(model.n_iter_[0])}
    q=np.clip((x[:32]-mean)/std,-8.,8.)@np.array(out['coef'])+out['intercept']
    np.testing.assert_allclose(q,model.decision_function(a[:32]),atol=1e-8)
    return out
def logits(model,x):
    return np.clip((x-np.asarray(model['mean']))/np.asarray(model['std']),-8.,8.)@np.asarray(model['coef'])+float(model['intercept'])
def exact_rank(score,retention):
    score=np.asarray(score,float);N=len(score);k=int(np.floor(retention*N+1e-10))
    idx=np.lexsort((np.random.default_rng(TIE_SEED).random(N),score));keep=np.zeros(N,bool);keep[idx[:k]]=True
    return keep
def runs(v):
    prev=np.vstack([np.zeros((1,v.shape[1]),bool),v[:-1]]);starts=int((v&~prev).sum());run=np.zeros(v.shape[1],int);long=0
    for m in v:run=np.where(m,run+1,0);long=max(long,int(run.max()))
    return starts,long
def decision_metrics(e,keep):
    y=e['y'].astype(bool);k=np.asarray(keep,bool)
    f=np.zeros(e['mask'].shape,bool);f[e['mask']]=k&y
    starts,long=runs(f);n=int(k.sum());bad=int((k&y).sum());good=n-bad
    return {'native_candidates':len(y),'native_false':int(y.sum()),'admitted':n,'true':good,'false':bad,'abstained':int(len(y)-n),
            'coverage':n/max(1,len(y)),'false_among_admitted':bad/n if n else None,
            'true_retention':good/max(1,int((~y).sum())),'false_runs':starts,'longest_false_run_ticks':long}
def probability_metrics(p,y):
    p=np.asarray(p,float);y=np.asarray(y,int)
    if not len(y):return None
    ece=0.;bn=np.minimum(9,np.maximum(0,(10*p).astype(int)))
    for i in range(10):
        m=bn==i
        if m.any():ece+=m.mean()*abs(float(p[m].mean()-y[m].mean()))
    return {'conditional_false_Brier':float(np.mean((p-y)**2)),
            'conditional_false_NLL':float(-np.mean(np.log(np.maximum(np.where(y,p,1.-p),1e-12)))),
            'conditional_false_ECE10':float(ece),'conditional_false_AP':float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
            'native_candidates':len(y),'actual_false':int(y.sum())}
def leave_group_out(fit):
    groups=sorted(set(e['group'] for e in fit));records=[];best=None
    for C in C_GRID:
        out=[];rank_false=0.;rank_false_raw=0
        for g in groups:
            train_group=[e for e in fit if e['group']!=g];held=[e for e in fit if e['group']==g]
            model=train(train_group,C)
            for e,mult in zip(held,proposal_multiplicity(held)):
                z=logits(model,e['X']);k=exact_rank(z,.9);r=decision_metrics(e,k);raw=r['false'];effective=float(np.sum((k&e['y'].astype(bool))/np.maximum(1.,mult)));rank_false+=effective;rank_false_raw+=raw
                out.append({'id':e['plan']['id'],'group':g,'primary90':r,'effective_false_after_matched_view_weighting':effective,
                            'raw_ranking_AP':float(average_precision_score(e['y'],z)) if len(np.unique(e['y']))==2 else None})
        rec={'C':C,'sum_held_group_90_false':rank_false,'sum_raw_view_90_false':rank_false_raw,'held_group_metrics':out};records.append(rec)
        print(f'fit-only leave-group-out C={C} false at 90%={rank_false}',flush=True)
        if best is None or rank_false<best[0]:best=(rank_false,C)
    return best[1],records
def platt(scores,episodes,random=False):
    y=np.concatenate([e['y'] for e in episodes]);z=np.concatenate(scores)
    weights=np.concatenate([np.full(len(e['y']),1./max(1,len(e['y']))) for e in episodes]);weights/=weights.sum()
    if random:
        p=(float(weights@y)+1e-9);return {'a':0.,'b':float(np.log(p/(1-p))),'mean':0.,'scale':1.}
    mu=float(np.sum(weights*z));sd=float(np.sqrt(np.sum(weights*(z-mu)**2)));sd=max(sd,1e-8);r=np.clip((z-mu)/sd,-20.,20.)
    def objective(ab):
        zz=ab[0]*r+ab[1];return float(np.sum(weights*(np.logaddexp(0.,zz)-y*zz))+.001*ab[0]**2)
    init=np.array([.5,float(np.log((weights@y+1e-8)/(1-weights@y+1e-8)))])
    ans=minimize(objective,init,method='L-BFGS-B',bounds=[(0.,20.),(-30.,30.)])
    assert ans.success,(ans.message,'Platt calibration')
    return {'a':float(ans.x[0]),'b':float(ans.x[1]),'mean':mu,'scale':sd}
def prob(cal,z):
    return expit(cal['a']*np.clip((z-cal['mean'])/cal['scale'],-20.,20.)+cal['b'])
def thresholds(scores):
    z=np.concatenate(scores);out={}
    for r in RETENTION:
        k=int(np.floor(len(z)*r));out[str(r)]=float(np.partition(z,max(0,k-1))[max(0,k-1)])
    return out
def evaluate(scores,episodes,cal,th):
    out=[]
    for s,e in zip(scores,episodes):
        row={'id':e['plan']['id'],'scenario':e['plan']['scenario'],'group':e['group'],
             'native_full':decision_metrics(e,np.ones(len(e['y']),bool)),
             'proper_metrics':probability_metrics(prob(cal,s),e['y']),'matched':{},'operational':{}}
        for r in RETENTION:
            row['matched'][str(r)]=decision_metrics(e,exact_rank(s,r))
            row['operational'][str(r)]=decision_metrics(e,s<=th[str(r)])
        out.append(row)
    return out
def totals(rows,key='matched',fraction='0.9'):
    z=[r[key][fraction] for r in rows] if key!='native_full' else [r[key] for r in rows]
    return {k:sum(r[k] for r in z) for k in ('native_candidates','native_false','admitted','true','false','abstained','false_runs')}|{'longest_false_run_ticks':max(r['longest_false_run_ticks'] for r in z)}
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--data',type=Path,required=True);a.add_argument('--prior-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--h2-manifest',type=Path);a.add_argument('--h2-data',type=Path);a.add_argument('--h1-frozen',type=Path);args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    assert sha(Path(__file__).with_name('approved_new_test_manifest.json'))==APPROVED_TEST_SHA
    prior_path=args.prior_dir/'final-augmented/model.json';assert sha(prior_path)==PRIOR_SHA
    sys.path.insert(0,str(args.prior_dir));prior=json.loads(prior_path.read_text())
    fit_plan,cal_plan=plans(args.data,args.h2_manifest)
    registered_fit=[episode(args.data,p,prior,False,args.h2_data or (args.h2_manifest.parent if args.h2_manifest else None)) for p in fit_plan]
    fit=[e for e in registered_fit if not e['exact_duplicate_matched_view']]
    duplicates=[e['plan']['id'] for e in registered_fit if e['exact_duplicate_matched_view']]
    print('Exact matched causal duplicates excluded from effective fit',duplicates,flush=True)
    if args.h2_manifest and len(duplicates)==4:
        # All approved matched views have NO unique causal features or actions.
        # Preserve evidence and explicitly alias H1, rather than represent an
        # identical-label refit as additional research or choose by score.
        assert args.h1_frozen is not None
        h1=json.loads(args.h1_frozen.read_text());h1sha=sha(args.h1_frozen)
        assert h1sha=='b1c685cec0b6b75a9437528b2488442a333dccf1692dd1c00e8905371ef23508'
        assert h1['variant']=='H1' and h1['fit_plan']==[e['plan'] for e in fit] and h1['calibration_plan']==cal_plan
        assert h1['approved_untouched_test_manifest_sha256']==APPROVED_TEST_SHA
        # Verify current fit/cal data identities against already frozen H1.
        for e in fit:assert h1['data_hashes'][e['plan']['id']]['npz']==e['data_sha256'] and h1['data_hashes'][e['plan']['id']]['receipt']==e['receipt_sha256']
        for q in cal_plan:
            root=args.data/'episodes'/q['id'];assert sha(root/'data.npz')==h1['data_hashes'][q['id']]['npz'] and sha(root/'receipt.json')==h1['data_hashes'][q['id']]['receipt']
        source=Path(__file__).parent
        all_hashes=dict(h1['data_hashes'])
        all_hashes.update({e['plan']['id']:{'npz':e['data_sha256'],'receipt':e['receipt_sha256'],'group':e['group'],'exact_duplicate_matched_view':e['exact_duplicate_matched_view']} for e in registered_fit})
        h2={**h1,'variant':'H2','alias_of_H1_model_sha256':h1sha,'no_new_unique_observations':True,'fit_plan':fit_plan,
            'effective_fit_plan':[e['plan'] for e in fit],'exact_duplicate_matched_views':duplicates,'h2_manifest_sha256':sha(args.h2_manifest),
            'source_hashes':{k:sha(source/k) for k in ('fit_hazard.py','hazard_features.py','protocol.md','approved_new_test_manifest.json')},'data_hashes':all_hashes}
        write(args.out/'model.json',h2)
        report=json.loads((args.h1_frozen.parent/'metrics.json').read_text())
        report.update(scope='H2 exact duplicate identity audit only; no new fit or calibration, H1 weights and thresholds unchanged',model_sha256=sha(args.out/'model.json'),alias_of_H1_model_sha256=h1sha,registered_fit_views=len(registered_fit),effective_fit_views=len(fit),exact_duplicate_matched_views=duplicates)
        write(args.out/'metrics.json',report);print(json.dumps({'model_sha256':sha(args.out/'model.json'),'alias_of_H1_model_sha256':h1sha,'all_four_exact_duplicates':duplicates},indent=2));return
    cal=[episode(args.data,p,prior,True) for p in cal_plan]
    C,cv=leave_group_out(fit);model=train(fit,C);score=[logits(model,e['X']) for e in cal]
    scores={'hazard':score}
    for k in cal[0]['baselines']:scores[k]=[e['baselines'][k] for e in cal]
    calibration={};metrics={}
    for k,s in scores.items():
        c=platt(s,cal,random=k=='random');th=thresholds(s)
        calibration[k]={'platt':c,'score_thresholds':th,'risk_probability_thresholds':{r:float(prob(c,z)) for r,z in th.items()}}
        metrics[k]=evaluate(s,cal,c,th)
    sums={k:{str(r):totals(z,fraction=str(r)) for r in RETENTION} for k,z in metrics.items()}
    best_base=min((k for k in sums if k!='hazard'),key=lambda k:(sums[k]['0.9']['false'],sums[k]['0.9']['longest_false_run_ticks'],k))
    source=Path(__file__).parent
    artefact={'format':'native-conditioned-false-vacancy-hazard-v1','variant':'H2' if args.h2_manifest else 'H1','approved_untouched_test_manifest_sha256':APPROVED_TEST_SHA,
              'source_hashes':{k:sha(source/k) for k in ('fit_hazard.py','hazard_features.py','protocol.md','approved_new_test_manifest.json')},
              'original_frozen_occupancy_prior_sha256':PRIOR_SHA,'features':list(FEATURES),'feature_validity_mask_appended':True,'model':model,'calibration':calibration,
              'fit_plan':fit_plan,'effective_fit_plan':[e['plan'] for e in fit],'exact_duplicate_matched_views':duplicates,'calibration_plan':cal_plan,'h2_manifest_sha256':sha(args.h2_manifest) if args.h2_manifest else None,
              'data_hashes':{e['plan']['id']:{'npz':e['data_sha256'],'receipt':e['receipt_sha256'],'group':e['group'],'exact_duplicate_matched_view':e['exact_duplicate_matched_view']} for e in registered_fit+cal},
              'fit_cv':cv,'calibration_totals':sums,'strongest_calibration_baseline_90':best_base}
    write(args.out/'model.json',artefact);model_sha=sha(args.out/'model.json')
    report={'scope':'fit and layout4 calibration only; no new test features, labels or outcomes opened','model_sha256':model_sha,'selected_C':C,
       'fit_native_candidates':sum(len(e['y']) for e in fit),'fit_actual_false':sum(int(e['y'].sum()) for e in fit),
       'cal_native_candidates':sum(len(e['y']) for e in cal),'cal_actual_false':sum(int(e['y'].sum()) for e in cal),
       'fit_group_count':len(set(e['group'] for e in fit)),'registered_fit_views':len(registered_fit),'effective_fit_views':len(fit),'exact_duplicate_matched_views':duplicates,'fit_cv':cv,'calibration':metrics,'calibration_totals':sums,'strongest_calibration_baseline_90':best_base}
    write(args.out/'metrics.json',report);print(json.dumps({'model_sha256':model_sha,'selected_C':C,'calibration_totals':sums,'strongest_calibration_baseline_90':best_base},indent=2))
if __name__=='__main__':main()
