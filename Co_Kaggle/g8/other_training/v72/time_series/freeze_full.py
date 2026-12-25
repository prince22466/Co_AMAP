"""Refit the three predeclared candidates on all old+new FIT, then freeze them.
No CAL/final or fresh held-out data loaded. The two factorized candidates are
research alternatives, not selected for promotion.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import sys
from pathlib import Path
import numpy as np
import train as T
import fit_oof as B
import fit_expanded as E
from resume_expanded import fit_lazy

def main():
    oldroot,newroot,out,oof=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);data=[E.load(oldroot,n) for n in E.OLD]+[E.load(newroot,n) for n in E.NEW];B.write(out/'fit_lock.json',dict(scope='full FIT refit for fresh model-only test; no heldout labels',fit=[{'name':e['name'],'hash':e['data_hash'],'parent':e['parent'],'climate':e['climate']} for e in data],source_sha256=T.sha(__file__),oof_results_sha256=T.sha(oof),models=['calendar_survival','factor_snapshot','factor_gru'],fixed_thresholds=B.THRESHOLDS,epochs=12))
    base,logs=B.run_train(data,'calendar_survival');p,mu,std=base;np.savez_compressed(out/'calendar_survival.npz',**p,mean=mu,std=std);B.write(out/'calendar_train.json',logs)
    for s in ('snapshot','gru'):
        m,logs=fit_lazy(data,base,s);p,mu,std=m;np.savez_compressed(out/('factor_'+s+'.npz'),**p,mean=mu,std=std);B.write(out/(s+'_train.json'),logs)
    B.write(out/'checkpoint_lock.json',dict(checkpoints={s:T.sha(out/(s+'.npz')) for s in ('calendar_survival','factor_snapshot','factor_gru')},fit_lock_sha256=T.sha(out/'fit_lock.json'),scope='frozen before new fresh held-out data collection; model-only research, no deployable policy'))
    print('FROZEN',T.sha(out/'checkpoint_lock.json'),flush=True)
if __name__=='__main__':main()
