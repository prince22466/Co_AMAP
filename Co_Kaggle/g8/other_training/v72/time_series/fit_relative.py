"""FIT-only robust, seasonal room-history residual. Calendar is a fixed offset.
Causal rolling room and cross-room normalization; no labels as live features.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import sys,time
from pathlib import Path
import numpy as np
import fit_oof as B
from train import FIT,load_episode,norm_fit,prepare,sha,H,SEED
from temporal_model import forward,backward,Adam,init

# Stable physical signals in the original spec. Relative features are defined
# mathematically and calculated with only present/past observations. A day lag
# is an architectural history length, not an occupancy schedule decision rule.
INDICES=[0,1,2,3,7,9,10,13,14,17,20,22,23,24,25,26,27,28,29,30,31,32,33]
LAGS=(12,36,72,288,576)


def relative_features(e):
    z=e['full'][:,:,:43][:,:,INDICES].copy().astype('float32');n,r,d=z.shape
    valid=np.isfinite(z);v=np.where(valid,z,0.);c=np.concatenate([np.zeros((1,r,d),np.float64),np.cumsum(v,axis=0,dtype=np.float64)]);q=np.concatenate([np.zeros((1,r,d),np.float64),np.cumsum(v.astype(np.float64)**2,axis=0)]);nn=np.concatenate([np.zeros((1,r,d),np.int32),np.cumsum(valid,axis=0,dtype=np.int32)]);k=np.arange(n)+1;j=np.maximum(k-24,0);count=nn[k]-nn[j];mean=(c[k]-c[j])/np.maximum(count,1);var=np.maximum(0,(q[k]-q[j])/np.maximum(count,1)-mean*mean);rel=np.where(valid & (count>=2),np.clip((z-mean)/np.maximum(np.sqrt(var),1e-4),-5,5),np.nan).astype('float32')
    # Standardize relative to other rooms at the same causal instant.
    den=valid.sum(1,keepdims=True);avg=v.sum(1,keepdims=True)/np.maximum(den,1);std=np.sqrt((np.where(valid,z-avg,0.)**2).sum(1,keepdims=True)/np.maximum(den,1));peer=np.where(valid,np.clip((z-avg)/np.maximum(std,1e-4),-5,5),np.nan).astype('float32')
    # Include temperature/thermal residual relative to peers; day memories use
    # the same locally normalized features, so absolute seasonal offsets do not
    # multiply into OOD logits. Missing history is explicitly indicated.
    dyn=np.concatenate([rel,peer],2);blocks=[e['base'],dyn,np.isfinite(dyn).astype('float32')];lagcols=np.arange(0,dyn.shape[-1],2)
    for lag in LAGS:
        m=np.full((n,r,len(lagcols)),np.nan,np.float32);m[lag:]=dyn[:-lag,:,lagcols];blocks.extend([m,np.isfinite(m).astype('float32')])
    return {**e,'full':np.concatenate(blocks,2).astype('float32')}

def train_resid(fit,base,penalty,epoch=12):
    mu,std=norm_fit(fit,'gru');X,Y,M,_=prepare(fit,'gru',mu,std);bp,bmu,bstd=base;BX,_,_,_=prepare(fit,'calendar',bmu,bstd);offset=forward(bp,BX)[0][:,:H].copy();p=init(X.shape[-1],16,SEED+22);p['O'][:,:H]=0.;p['ob'][:H]=0.;rng=np.random.default_rng(SEED+22);opt=Adam(p,lr=.0015)
    logs=[]
    for ep in range(epoch):
        idx=rng.choice(len(X),min(len(X),24000),replace=False);loss=[];st=time.monotonic()
        for i in range(0,len(idx),512):
            b=idx[i:i+512];pred,ctx=forward(p,X[b],True);residual=pred[:,:H].copy();pred[:,:H]+=offset[b];l,dy=B.hazard_nll(pred,Y[b],M[b]);dy[:,:H]+=2*penalty*residual/residual.size;opt.step(p,backward(p,X[b],dy,ctx));loss.append(l)
        logs.append(dict(epoch=ep+1,nll=float(np.mean(loss)),seconds=time.monotonic()-st));print('relative',penalty,logs[-1],flush=True)
    return (p,mu,std),logs

def main():
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);prior=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=False);fit0=[load_episode(root,n) for n in FIT];fit=[relative_features(e) for e in fit0];del fit0
    # Fixed penalisations tested on FIT only; no CAL reading.
    penalties=(.002,.02);results={str(q):[] for q in penalties};B.write(out/'lock.json',dict(scope='FIT-only leave-one-climate-out causal relative/seasonal residual; previous FIT OOF is development evidence',source_sha256=sha(__file__),penalties=penalties,lag_ticks=LAGS,prior_lock_sha256=sha(prior/'lock.json'),fit=[{'name':e['name'],'hash':e['data_hash']} for e in fit]))
    for fold in sorted({e['climate'] for e in fit}):
        train=[e for e in fit if e['climate']!=fold];held=[e for e in fit if e['climate']==fold];print('FOLD',fold,flush=True);d=out/fold;d.mkdir();z=np.load(prior/fold/'calendar_survival.npz',allow_pickle=False);base=({k:z[k] for k in z.files if k not in ('mean','std')},z['mean'],z['std'])
        for q in penalties:
            model,logs=train_resid(train,base,q);p,mu,std=model;np.savez_compressed(d/('residual_'+str(q)+'.npz'),**p,mean=mu,std=std);B.write(d/('train_'+str(q)+'.json'),logs);rows=B.evaluate(held,'calendar_gru_residual',model,base);results[str(q)]+=rows;B.write(d/('held_'+str(q)+'.json'),dict(rows=rows,summary=B.summarize(rows)));print('HELD',fold,q,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in B.summarize(rows).items()],flush=True)
    combined={s:dict(rows=rows,summary=B.summarize(rows)) for s,rows in results.items()};B.write(out/'oof_results.json',combined);print('OOF',[(s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in x['summary'].items()]) for s,x in combined.items()],flush=True)
if __name__=='__main__':main()
