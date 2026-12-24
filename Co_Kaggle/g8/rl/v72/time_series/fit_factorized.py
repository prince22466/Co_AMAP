"""FIT-only vacancy-history factorization. Never reads CAL/final labels."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import sys,time
from pathlib import Path
import numpy as np
import fit_oof as B
from fit_relative import relative_features
from train import FIT,load_episode,norm_fit,prepare,sha,H,SEED
from temporal_model import forward,backward,Adam,init
from factorized import factor_loss,arrival_cdf,vacancy_streak


def data(root,n):
    e=load_episode(root,n);e=relative_features(e)
    # Compact preceding-hour and 24-hour causally normalized histories; same
    # shape no matter how many rooms. The auxiliary labels are kept separate.
    e['full']=e['full'][:,:, :18+92+4*46]  # 18 cal+92 dynamic/mask+four lag blocks
    with np.load(root/n/'data.npz',allow_pickle=False) as z:st=vacancy_streak(z['count_now'])
    e['streak_label']=st[e['Ti'],e['Ri']];return e

def train_factor(fit,base,style):
    mu,std=norm_fit(fit,style);X,Y,M,_=prepare(fit,style,mu,std);S=np.concatenate([e['streak_label'] for e in fit]);bp,bmu,bstd=base;BX,_,_,_=prepare(fit,'calendar',bmu,bstd);offset=forward(bp,BX)[0][:,:H].copy();p=init(X.shape[-1],20,SEED+22);p['O'][:,:H]=0.;p['ob'][:H]=0.;p['ob'][H:2*H]=0.;rng=np.random.default_rng(SEED+22);opt=Adam(p,lr=.002);logs=[]
    for ep in range(12):
        idx=rng.choice(len(X),min(len(X),24000),replace=False);loss=[];st=time.monotonic()
        for i in range(0,len(idx),512):
            b=idx[i:i+512];pred,ctx=forward(p,X[b],True);l,dy=factor_loss(pred,offset[b],Y[b],M[b],S[b]);B.require(np.isfinite(l),'nonfinite loss');opt.step(p,backward(p,X[b],dy,ctx));loss.append(l)
        logs.append(dict(epoch=ep+1,loss=float(np.mean(loss)),seconds=time.monotonic()-st));print(style,logs[-1],flush=True)
    return (p,mu,std),logs

def preds(episodes,kind,model,base):
    style=kind.split('_')[-1];p,mu,std=model;X,Y,M,sizes=prepare(episodes,style,mu,std);bp,bmu,bstd=base;BX,_,_,_=prepare(episodes,'calendar',bmu,bstd);offset=forward(bp,BX)[0][:,:H];y=np.concatenate([forward(p,X[i:i+1024])[0] for i in range(0,len(X),1024)]);return arrival_cdf(y,offset),sizes

def main():
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);prior=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=False);fit=[data(root,n) for n in FIT];styles=('snapshot','gru');res={s:[] for s in styles};B.preds=preds;B.write(out/'lock.json',dict(scope='FIT-only factorized vacancy-history hazard, offline auxiliary targets, no CAL or independent evaluation',fit=[{'name':e['name'],'hash':e['data_hash']} for e in fit],source_sha256=sha(__file__),factor_sha256=sha(Path(__file__).parent/'factorized.py'),prior_lock_sha256=sha(prior/'lock.json'),aux_weight=.3,penalty=.002,styles=styles))
    for fold in sorted({e['climate'] for e in fit}):
        tr=[e for e in fit if e['climate']!=fold];held=[e for e in fit if e['climate']==fold];print('FOLD',fold,flush=True);d=out/fold;d.mkdir();z=np.load(prior/fold/'calendar_survival.npz',allow_pickle=False);base=({k:z[k] for k in z.files if k not in ('mean','std')},z['mean'],z['std'])
        for s in styles:
            model,logs=train_factor(tr,base,s);p,mu,std=model;np.savez_compressed(d/(s+'.npz'),**p,mean=mu,std=std);B.write(d/(s+'_training.json'),logs);rows=B.evaluate(held,'factor_'+s,model,base);res[s]+=rows;B.write(d/(s+'_held.json'),dict(rows=rows,summary=B.summarize(rows)));print('HELD',fold,s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in B.summarize(rows).items()],flush=True)
    combined={s:dict(rows=rows,summary=B.summarize(rows)) for s,rows in res.items()};B.write(out/'oof_results.json',combined);print('OOF',[(s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in x['summary'].items()]) for s,x in combined.items()],flush=True)
if __name__=='__main__':main()
