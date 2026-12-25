"""Resume expanded FIT run after memory pressure. Preserve already-completed folds,
stream only requested history minibatches for incomplete models. No CAL/final.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import sys,json,time
from pathlib import Path
import numpy as np
import train as T
import fit_oof as B
import fit_factorized as F
import fit_expanded as E
from temporal_model import forward,backward,Adam,init
from factorized import factor_loss,arrival_cdf

class WindowStore:
    def __init__(self,episodes,style,mu,std):
        key='base' if style=='calendar' else 'full';self.steps=np.arange(T.W) if style=='gru' else np.array([T.W-1]);self.e=episodes;self.x=[];self.sizes=[len(e['Ti']) for e in episodes];self.ends=np.cumsum([0]+self.sizes);self.dim=episodes[0][key].shape[-1]
        for e in episodes:
            x=e[key];self.x.append(np.clip(np.where(np.isfinite(x),(x-mu)/std,0.),-10,10).astype('float32'))
    def __len__(self):return int(self.ends[-1])
    def batch(self,idx):
        idx=np.asarray(idx);out=np.empty((len(idx),len(self.steps),self.dim),np.float32)
        for i,e in enumerate(self.e):
            pos=np.flatnonzero((idx>=self.ends[i])&(idx<self.ends[i+1]));ind=idx[pos]-self.ends[i];ti=e['Ti'][ind,None]-(T.W-1)+self.steps;out[pos]=self.x[i][ti,e['Ri'][ind,None],:]
        return out

def fit_lazy(fit,base,style):
    mu,std=T.norm_fit(fit,style);X=WindowStore(fit,style,mu,std);Y=np.concatenate([e['target'] for e in fit]);M=np.concatenate([e['risk'] for e in fit]);S=np.concatenate([e['streak_label'] for e in fit]);bp,bmu,bstd=base;BX=WindowStore(fit,'calendar',bmu,bstd);offset=np.concatenate([forward(bp,BX.batch(np.arange(i,min(len(BX),i+1024))))[0][:,:T.H] for i in range(0,len(BX),1024)]);p=init(X.dim,20,T.SEED+22);p['O'][:,:T.H]=0.;p['ob'][:T.H]=0.;p['ob'][T.H:2*T.H]=0.;rng=np.random.default_rng(T.SEED+22);opt=Adam(p,lr=.002);logs=[]
    for ep in range(12):
        idx=rng.choice(len(X),min(len(X),24000),replace=False);loss=[];st=time.monotonic()
        for i in range(0,len(idx),512):
            b=idx[i:i+512];x=X.batch(b);pred,ctx=forward(p,x,True);l,dy=factor_loss(pred,offset[b],Y[b],M[b],S[b]);B.require(np.isfinite(l),'nonfinite loss');opt.step(p,backward(p,x,dy,ctx));loss.append(l)
        logs.append(dict(epoch=ep+1,loss=float(np.mean(loss)),seconds=time.monotonic()-st));print(style,logs[-1],flush=True)
    return (p,mu,std),logs

def pred_lazy(ep,kind,model,base):
    style=kind.split('_')[-1];p,mu,std=model;X=WindowStore(ep,style,mu,std);bp,bmu,bstd=base;BX=WindowStore(ep,'calendar',bmu,bstd);allp=[]
    for i in range(0,len(X),1024):
        j=np.arange(i,min(i+1024,len(X)));y=forward(p,X.batch(j))[0];off=forward(bp,BX.batch(j))[0][:,:T.H];allp.append(arrival_cdf(y,off))
    return np.concatenate(allp),X.sizes

def load_model(p):
    with np.load(p,allow_pickle=False) as z:return ({k:z[k] for k in z.files if k not in ('mean','std')},z['mean'],z['std'])

def main():
    oldroot,newroot,out=map(Path,sys.argv[1:]);lk=json.loads((out/'lock.json').read_text());B.require(lk['source_sha256']==T.sha(Path(__file__).parent/'fit_expanded.py'),'original protocol mismatch');data=[E.load(oldroot,n) for n in E.OLD]+[E.load(newroot,n) for n in E.NEW];B.require({e['name']:e['data_hash'] for e in data}=={e['name']:e['data_hash'] for e in lk['fit']},'dataset changed');styles=('calendar_survival','factor_snapshot','factor_gru');results={s:[] for s in styles};original=B.preds
    completed={}
    for fold in sorted({e['climate'] for e in data}):
        d=out/fold
        for s in styles:
            files=[d/(s+'.npz'),d/(s+'_training.json'),d/(s+'_held.json')];exists=[p.exists() for p in files];B.require(all(exists) or not any(exists),'partial prior checkpoint: manual audit required');
            if all(exists):completed[f'{fold}/{s}']={p.name:T.sha(p) for p in files}
    B.write(out/'resume_lock.json',dict(scope='memory-only batching resume; no completed fold retraining; same feature selection/seed/objective/epochs',prior_lock_sha256=T.sha(out/'lock.json'),resume_source_sha256=T.sha(__file__),preserved_checkpoints=completed))
    for fold in sorted({e['climate'] for e in data}):
        tr=[e for e in data if e['climate']!=fold];held=[e for e in data if e['climate']==fold];print('FOLD',fold,flush=True);d=out/fold;d.mkdir(exist_ok=True);base=None
        for s in styles:
            if f'{fold}/{s}' in completed:
                rows=json.loads((d/(s+'_held.json')).read_text())['rows'];print('PRESERVED',fold,s,flush=True)
                if s=='calendar_survival':base=load_model(d/(s+'.npz'))
            else:
                if s=='calendar_survival':model,logs=B.run_train(tr,s);base=model;B.preds=original
                else:model,logs=fit_lazy(tr,base,s.split('_')[-1]);B.preds=pred_lazy
                p,mu,std=model;np.savez_compressed(d/(s+'.npz'),**p,mean=mu,std=std);B.write(d/(s+'_training.json'),logs);rows=B.evaluate(held,s,model,base)
                for row in rows:row['parent']='corrected6157' if row['id'] in E.NEW else 'historical_e119'
                B.write(d/(s+'_held.json'),dict(rows=rows,summary=B.summarize(rows)))
            results[s]+=rows;print('HELD',fold,s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in B.summarize(rows).items()],flush=True)
    combined={s:dict(rows=rows,summary=B.summarize(rows),new_corrected=B.summarize([r for r in rows if r['parent']=='corrected6157']),historical=B.summarize([r for r in rows if r['parent']=='historical_e119'])) for s,rows in results.items()};B.write(out/'oof_results.json',combined);print('OOF_NEW_CORRECTED',[(s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in x['new_corrected'].items()]) for s,x in combined.items()],flush=True)
if __name__=='__main__':main()
