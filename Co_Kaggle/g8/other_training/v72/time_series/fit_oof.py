"""FIT-only leave-one-climate-out arrival survival objective experiment.
No CAL/final or historical independent prefixes are opened by this script.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
from train import FIT,load_episode,norm_fit,prepare,sha,require,HORIZONS,H,SEED
from temporal_model import forward,backward,Adam,linear_init,init,sigmoid
from forecast_eval import score_forecast_events

STYLES=('calendar_survival','gru_survival','calendar_gru_residual')
THRESHOLDS=(.025,.05,.1,.2,.3,.5)
EPOCHS=12;SAMPLES=24000

def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v))))+'\n')
def hazard_nll(pred,Y,M):
    z=pred[:,:H];y=Y[:,:H];d=max(1.,float(M.sum()));l=float(((np.logaddexp(0,z)-y*z)*M).sum()/d);dy=np.zeros_like(pred);dy[:,:H]=(sigmoid(z)-y)*M/d;return l,dy

def run_train(fit,kind,base=None):
    style='calendar' if kind=='calendar_survival' else 'gru';mu,std=norm_fit(fit,style);X,Y,M,_=prepare(fit,style,mu,std);rng=np.random.default_rng(SEED+22);p=linear_init(X.shape[-1]) if style=='calendar' else init(X.shape[-1],24,SEED+22);offset=None
    if kind=='calendar_gru_residual':
        require(base is not None,'base missing');b,bmu,bstd=base;BX,_,_,_=prepare(fit,'calendar',bmu,bstd);offset=forward(b,BX)[0][:,:H].copy();p['O'][:,:H]=0.;p['ob'][:H]=0.
    opt=Adam(p,lr=.002);logs=[]
    for ep in range(EPOCHS):
        idx=rng.choice(len(X),min(len(X),SAMPLES),replace=False);loss=[];st=time.monotonic()
        for i in range(0,len(idx),512):
            b=idx[i:i+512];pred,ctx=forward(p,X[b],True)
            if offset is not None:pred[:,:H]+=offset[b]
            l,dy=hazard_nll(pred,Y[b],M[b]);require(np.isfinite(l),'nonfinite loss');opt.step(p,backward(p,X[b],dy,ctx));loss.append(l)
        logs.append(dict(epoch=ep+1,nll=float(np.mean(loss)),seconds=time.monotonic()-st));print(kind,logs[-1],flush=True)
    return (p,mu,std),logs

def preds(episodes,kind,model,base):
    p,mu,std=model;X,Y,M,sizes=prepare(episodes,'calendar' if kind=='calendar_survival' else 'gru',mu,std);raw=np.concatenate([forward(p,X[i:i+1024])[0][:,:H] for i in range(0,len(X),1024)])
    if kind=='calendar_gru_residual':
        b,bmu,bstd=base;BX,_,_,_=prepare(episodes,'calendar',bmu,bstd);raw+=forward(b,BX)[0][:,:H]
    return 1-np.cumprod(1-sigmoid(raw),axis=1),sizes

def cohort_alerts(e,pp,support,horizon,th):
    n,r=pp.shape;h=horizon//5;groups={};T=[z for z in e['events'] if z['kind']=='long'];
    for j in range(r):
        ev=[z for z in T if z['room']==j];sc={z['t']:z['cohort'] for z in ev if z['t']+1>=h};matched=set();edge=np.flatnonzero((support[:,j]&(pp[:,j]>=th))&~np.r_[False,(support[:-1,j]&(pp[:-1,j]>=th))]);
        for z in edge:
            op=next((x['t'] for x in ev if z<=x['t']<z+h),None)
            if op is not None:matched.add(op)
        for t,k in sc.items():
            a=groups.setdefault(k,{'events':0,'matched':0});a['events']+=1;a['matched']+=int(t in matched)
    return groups

def evaluate(episodes,kind,model,base):
    P,sizes=preds(episodes,kind,model,base);i=0;rows=[]
    for e,n in zip(episodes,sizes):
        A=P[i:i+n];E=e['target'][:,:H].cumsum(1)>0;r=e['y'].shape[1];t=len(e['y']);row=dict(id=e['name'],climate=e['climate'],horizons={});i+=n
        for k in HORIZONS:
            j=k//5-1;pp=A[:,j];yy=E[:,j];full=np.full((t,r),np.nan);support=np.zeros((t,r),bool);full[e['Ti'],e['Ri']]=pp;support[e['Ti'],e['Ri']]=True;x=dict(AP=float(average_precision_score(yy,pp)) if yy.any() else None,brier=float(((pp-yy)**2).mean()),rows=len(yy),positives=int(yy.sum()),alerts={})
            for th in THRESHOLDS:
                f=score_forecast_events(e['y'],e['dt'],full,support,np.full_like(full,np.nan),horizon_minutes=k,threshold=th);x['alerts'][str(th)]={q:f[q] for q in ('events','matched_events','missed_events','false_alert_spells','duplicate_alert_spells','false_alert_minutes')};x['alerts'][str(th)]['cohorts']=cohort_alerts(e,full,support,k,th);require(sum(z['events'] for z in x['alerts'][str(th)]['cohorts'].values())==f['events'] and sum(z['matched'] for z in x['alerts'][str(th)]['cohorts'].values())==f['matched_events'],'cohort matcher differs')
            row['horizons'][str(k)]=x
        rows.append(row)
    return rows

def summarize(rows):
    out={}
    for k in HORIZONS:
        h=[r['horizons'][str(k)] for r in rows];a={'macro_AP':float(np.mean([x['AP'] for x in h if x['AP'] is not None])),'macro_Brier':float(np.mean([x['brier'] for x in h])),'alerts':{}}
        for th in THRESHOLDS:
            z=[x['alerts'][str(th)] for x in h];v={q:sum(x[q] for x in z) for q in ('events','matched_events','missed_events','false_alert_spells','duplicate_alert_spells','false_alert_minutes')};groups={}
            for x in z:
                for g,t in x['cohorts'].items():
                    y=groups.setdefault(g,{'events':0,'matched':0});y['events']+=t['events'];y['matched']+=t['matched']
            v['cohorts']=groups;a['alerts'][str(th)]=v
        out[str(k)]=a
    return out

def main():
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False);fit=[load_episode(root,n) for n in FIT];results={s:[] for s in STYLES};write(out/'lock.json',dict(scope='FIT-only retrospective cross-validation, not fresh independent validation; no CAL or acceptance',fit=[{k:e[k] for k in ('name','climate','building','data_hash')} for e in fit],source={k:sha(Path(__file__).parent/k) for k in ('fit_oof.py','train.py','temporal_model.py')},epochs=EPOCHS,samples=SAMPLES,thresholds=THRESHOLDS))
    for fold in sorted({e['climate'] for e in fit}):
        train=[e for e in fit if e['climate']!=fold];held=[e for e in fit if e['climate']==fold];print('FOLD',fold,flush=True);d=out/fold;d.mkdir();base=None
        # All algorithms & fixed threshold grid specified before any fold.
        for s in STYLES:
            model,logs=run_train(train,s,base);p,mu,std=model;np.savez_compressed(d/(s+'.npz'),**p,mean=mu,std=std);write(d/(s+'_training.json'),logs)
            if s=='calendar_survival':base=model
            rows=evaluate(held,s,model,base);results[s]+=rows;write(d/(s+'_held_fold.json'),dict(rows=rows,summary=summarize(rows)))
            print('HELD',fold,s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in summarize(rows).items()],flush=True)
    combined={s:dict(rows=rows,summary=summarize(rows)) for s,rows in results.items()};write(out/'oof_results.json',combined);print('OOF',json.dumps({s:{k:{'AP':v['macro_AP'],'Brier':v['macro_Brier']} for k,v in x['summary'].items()} for s,x in combined.items()}),flush=True)
if __name__=='__main__':main()
