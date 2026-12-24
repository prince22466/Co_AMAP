"""Frozen historical FIT/CAL temporal pilot. No independent/acceptance labels.
All training and thresholds use FIT; CAL is an already-used diagnostic split.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import sys, json, hashlib, argparse, time
from pathlib import Path
from datetime import datetime,timedelta
import numpy as np
from sklearn.metrics import average_precision_score
from temporal_model import HORIZON,init,linear_init,forward,backward,loss_grad,predict,Adam
BENCH=Path(os.environ.get('V72_ROOM_BENCH',str(Path(__file__).resolve().parent.parent/'room_arrival_eval')));sys.path.insert(0,str(BENCH))
from room_events import detect_room_events
from forecast_eval import score_forecast_events
FIT=tuple([f'tr{i:02d}' for i in range(1,10)]+[f'tr-transfer{i:02d}' for i in range(1,4)])
CAL=('ca01','ca02','ca03');PIN='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
W=12;H=HORIZON;SEED=701228;STYLE=('calendar','snapshot','gru');HORIZONS=(15,30,60)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    def scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(p).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=scalar)+'\n')
def require(c,m):
    if not c:raise RuntimeError(m)
def dates(array):return [datetime.fromisoformat(str(v).replace('Z','+00:00')) for v in array]

def load_episode(root,name):
    require(name in FIT+CAL,'unexpected split; acceptance forbidden');p=root/name;r=json.loads((p/'receipt.json').read_text());split='train' if name in FIT else 'calibration';require(r['plan']['split']==split and r['notebook_sha256']==PIN and r['data_sha256']==sha(p/'data.npz'),'input pin mismatch')
    with np.load(p/'data.npz',allow_pickle=False) as z:
        X=z['X'].astype('float32');G=z['global_X'].astype('float32');xvalid=z['X_valid'].astype(bool);gvalid=z['global_valid'].astype(bool);y=z['count_action'].astype('float32');now=z['count_now'];raw=z['raw_schedule'];as_=dates(z['action_label_start']);ae=dates(z['action_label_end']);ls=dates(z['label_start']);le=dates(z['label_end']);room_names=z['feature_names'].tolist();global_names=z['global_feature_names'].tolist()
    require(np.array_equal(y[:-2],now[2:]) and r['all_reward_t_minus2_checks']==len(y)-2,'t+2 alignment');require(len(X)==len(y) and X.shape[:2]==y.shape and np.isfinite(y).all() and (y>=0).all(),'invalid shapes')
    dec=[v-timedelta(minutes=5) for v in as_];require(all(a==d+timedelta(minutes=5) and b==d+timedelta(minutes=10) and l==d-timedelta(minutes=5) and e==d for d,a,b,l,e in zip(dec,as_,ae,ls,le)),'label clock contract');dt=[d.isoformat() for d in dec]
    require(np.array_equal(np.isfinite(X),xvalid) and np.array_equal(np.isfinite(G),gvalid),'validity mismatch')
    n,R,_=X.shape;require(room_names[0]=='measured_K' and global_names[0]=='headcount_gateway' and global_names[4]=='clock_hour','feature schema mismatch')
    require(np.allclose(G[:,0],now.sum(1)),'public aggregate mismatch')
    # No room IDs, ground-truth room counts, native vacancy/cap/confidence, future
    # telemetry or native calendar recovery heuristics are used as model inputs.
    hour=G[:,4];weekday=G[:,5];calendar=np.column_stack([np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),np.sin(2*np.pi*weekday/7),np.cos(2*np.pi*weekday/7),raw,G[:,0]/R,G[:,1]/R,np.full(n,R,np.float32)]).astype('float32')
    calendar=np.concatenate([calendar,np.isfinite(calendar).astype('float32')],1)
    # Geometry/physics from the existing causal collector and shared context
    # over rooms; all cross-room summaries are current-timestep only.
    ctx_idx=[room_names.index(k) for k in ('measured_K','delta_measured_K','innovation_kW','observed_net_kW','previous1_damper_cmd','previous1_valve_cmd')];ctx=np.where(xvalid[:,:,ctx_idx],X[:,:,ctx_idx],0.);den=xvalid[:,:,ctx_idx].sum(1);mu=ctx.sum(1)/np.maximum(den,1);mu=np.where(den>0,mu,np.nan);global_extra=G[:,[6,14,15,16]];glob=np.concatenate([calendar,global_extra,np.isfinite(global_extra),mu,np.isfinite(mu)],axis=1).astype('float32');full=np.concatenate([X,xvalid.astype('float32'),np.broadcast_to(glob[:,None,:],(n,R,glob.shape[1]))],axis=2).astype('float32');base=np.broadcast_to(calendar[:,None,:],(n,R,calendar.shape[1])).copy()
    ev,_=detect_room_events(y,dt);indicator=np.zeros_like(y,bool)
    for e in ev:
        if e['kind']=='long':indicator[e['t'],e['room']]=True
    T=np.arange(W-1,n-H+1);Ti=np.broadcast_to(T[:,None],(len(T),R)).ravel();Ri=np.broadcast_to(np.arange(R),(len(T),R)).ravel();J=Ti[:,None]+np.arange(H);Y=y[J,Ri[:,None]];E=indicator[J,Ri[:,None]];risk=(np.cumsum(E,axis=1)-E)==0;target=np.concatenate([E&risk,Y>0,Y],axis=1).astype('float32')
    return dict(name=name,split=split,building=r['plan']['building_group'],climate=r['plan']['climate_group'],data_hash=r['data_sha256'],y=y,dt=dt,full=full,base=base,Ti=Ti,Ri=Ri,target=target,risk=risk,events=ev)

def norm_fit(episodes,style):
    k='base' if style=='calendar' else 'full';x=np.concatenate([e[k].reshape(-1,e[k].shape[-1]) for e in episodes],axis=0);valid=np.isfinite(x);num=valid.sum(0);mu=np.where(num>0,np.where(valid,x,0.).sum(0)/np.maximum(num,1),0.);var=np.where(valid,(np.where(valid,x,mu)-mu)**2,0.).sum(0)/np.maximum(num,1);std=np.maximum(np.sqrt(var),1e-4);return mu.astype('float32'),std.astype('float32')

def prepare(episodes,style,mu,std):
    k='base' if style=='calendar' else 'full';wins=[];ys=[];masks=[];sizes=[]
    for e in episodes:
        x=e[k];x=np.clip(np.where(np.isfinite(x),(x-mu)/std,0.),-10,10).astype('float32');steps=np.arange(W) if style=='gru' else np.array([W-1]);j=e['Ti'][:,None]-(W-1)+steps;v=x[j,e['Ri'][:,None],:];wins.append(v);ys.append(e['target']);masks.append(e['risk']);sizes.append(len(v))
    return np.concatenate(wins),np.concatenate(ys),np.concatenate(masks),sizes

def eval_probs(p,X):
    preds=[predict(p,X[i:i+1024]) for i in range(0,len(X),1024)];return tuple(np.concatenate([v[k] for v in preds]) for k in range(3))

def train_style(episodes,style,out,epochs,samples,seed):
    rng=np.random.default_rng(seed);mu,std=norm_fit(episodes,style);X,Y,M,sizes=prepare(episodes,style,mu,std);p=init(X.shape[-1],24,seed) if style=='gru' else linear_init(X.shape[-1]) if style=='calendar' else init(X.shape[-1],24,seed);opt=Adam(p,lr=.002);logs=[]
    for ep in range(epochs):
        start=time.monotonic();inds=rng.choice(len(X),size=min(samples,len(X)),replace=False);loss=[]
        for i in range(0,len(inds),512):
            b=inds[i:i+512];pred,ctx=forward(p,X[b],True);l,dy,parts=loss_grad(pred,Y[b],M[b]);require(np.isfinite(l),'nonfinite loss');g=backward(p,X[b],dy,ctx);opt.step(p,g);loss.append(parts)
        avg=np.mean(loss,0);rec=dict(epoch=ep+1,hazard_nll=float(avg[0]),occupancy_bce=float(avg[1]),count_poisson_nll=float(avg[2]),seconds=time.monotonic()-start);logs.append(rec);print(style,json.dumps(rec),flush=True)
    # Frozen checkpoint serialized before any CAL episode is opened.
    np.savez_compressed(out/(style+'.npz'),**p,mean=mu,std=std);write(out/(style+'_train.json'),logs);return p,mu,std

def eval_style(episodes,style,params,panel):
    p,mu,std=params;X,Y,M,sizes=prepare(episodes,style,mu,std);prob,occ,cnt=eval_probs(p,X);rows=[];i=0
    for e,n in zip(episodes,sizes):
        ia=slice(i,i+n);a,o,c=prob[ia],occ[ia],cnt[ia];target=e['target'];ev=target[:,:12].cumsum(axis=1)>0;r=e['y'].shape[1];t=len(e['y']);metrics=dict(id=e['name'],climate=e['climate'],rows=n,long_events=sum(z['kind']=='long' for z in e['events']),count_MAE_60min=float(np.abs(c-target[:,24:]).mean()),occupancy_brier_60min=float(((o-target[:,12:24])**2).mean()),horizons={})
        for k in HORIZONS:
            j=k//5-1;pp=a[:,j];yy=ev[:,j];full=np.full((t,r),np.nan);support=np.zeros((t,r),bool);full[e['Ti'],e['Ri']]=pp;support[e['Ti'],e['Ri']]=True
            metrics['horizons'][str(k)]=dict(brier=float(((pp-yy)**2).mean()),AP=float(average_precision_score(yy,pp)) if yy.any() else None,positive_rate=float(yy.mean()),alerts={})
            # Fixed threshold grid is diagnostic only; no threshold choice on CAL.
            for th in (.025,.05,.1,.2,.5):
                f=score_forecast_events(e['y'],e['dt'],full,support,np.full((t,r),np.nan),horizon_minutes=k,threshold=th);metrics['horizons'][str(k)]['alerts'][str(th)]={q:f[q] for q in ('events','matched_events','missed_events','false_alert_spells','duplicate_alert_spells','false_alert_minutes','event_recall','matched_recovery_unknown')}
        rows.append(metrics);i+=n
    return {'panel':panel,'model':style,'episodes':rows,'macro':{str(k):{'AP':float(np.mean([r['horizons'][str(k)]['AP'] for r in rows if r['horizons'][str(k)]['AP'] is not None])),'Brier':float(np.mean([r['horizons'][str(k)]['brier'] for r in rows])),'alerts':{str(th):{q:sum(r['horizons'][str(k)]['alerts'][str(th)][q] for r in rows) for q in ('events','matched_events','missed_events','false_alert_spells','duplicate_alert_spells','false_alert_minutes')} for th in (.025,.05,.1,.2,.5)}} for k in HORIZONS},'macro_count_mae':float(np.mean([r['count_MAE_60min'] for r in rows])),'macro_occupancy_brier':float(np.mean([r['occupancy_brier_60min'] for r in rows]))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--epochs',type=int,default=10);ap.add_argument('--samples',type=int,default=24000);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    fit=[load_episode(a.root,n) for n in FIT];fc={e['climate'] for e in fit};require(fc=={'fairbanks','phoenix','singapore'},'FIT climate mismatch')
    write(a.out/'fit_lock.json',dict(fit=[{k:e[k] for k in ('name','building','climate','data_hash')} for e in fit],cal_ids=CAL,lookback=W,horizon=H,epochs=a.epochs,samples=a.samples,seed=SEED,thresholds=[.025,.05,.1,.2,.5],source_hashes={k:sha(Path(__file__).parent/k) for k in ('train.py','temporal_model.py')},benchmark_source_sha256={k:sha(BENCH/k) for k in ('room_events.py','forecast_eval.py')},scope='training pilot only; prior e119 FIT/CAL; no acceptance/independent data; no recovery estimate; no deployable policy'))
    print('FIT rows',sum(len(e['Ti']) for e in fit),'long events',sum(sum(z['kind']=='long' for z in e['events']) for e in fit),flush=True)
    models={s:train_style(fit,s,a.out,a.epochs,a.samples,SEED+v) for v,s in enumerate(STYLE)}
    write(a.out/'checkpoint_lock.json',{s:sha(a.out/(s+'.npz')) for s in STYLE});print('checkpoint freeze complete',flush=True)
    cal=[load_episode(a.root,n) for n in CAL];require({e['climate'] for e in cal}=={'atlanta'} and not ({e['building'] for e in fit}&{e['building'] for e in cal}),'split leakage')
    results={s:eval_style(cal,s,models[s],'historical CAL diagnostic; no threshold selection or new independent evaluation') for s in STYLE};write(a.out/'cal_results.json',results)
    print('CAL RESULT',json.dumps({s:dict(macro=results[s]['macro'],count_mae=results[s]['macro_count_mae'],occupancy_brier=results[s]['macro_occupancy_brier']) for s in STYLE}),flush=True)
if __name__=='__main__':main()
