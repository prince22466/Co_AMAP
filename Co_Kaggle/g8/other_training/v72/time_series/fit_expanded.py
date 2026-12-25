"""Expanded FIT-only whole-climate folds; old e119 and freshly collected 6157
scenarios are separate evaluation cohorts. No old CAL/independent or new heldout.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import sys,json
from pathlib import Path
import numpy as np
import train as T
import fit_oof as B
import fit_factorized as F

NEW=tuple(f'tr-new{i:02d}' for i in range(1,7));OLD=T.FIT;OLD_PIN=T.PIN;NEW_PIN='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456';NEW_COLLECTOR='eb8ee6eea4107389919617546db846cf597a33e673db4a14c402da69725c1ce8';NEW_VIEW='b58847315201d1376beb90eaff0a2efdc830c9639c2771136007e36ac6414481'

def load(root,n):
    # New lock in this wrapper, never edits historical train.py or receipts.
    if n in NEW:
        r=json.loads((root/n/'receipt.json').read_text());T.require(r['source_code_sha256']==NEW_COLLECTOR and r['registered_view_sha256']==NEW_VIEW and r['notebook_sha256']==NEW_PIN,'fresh source identity mismatch')
    else:T.require(n in OLD,'unknown FIT ID')
    oldfit,oldpin=T.FIT,T.PIN
    try:
        if n in NEW:T.FIT=NEW;T.PIN=NEW_PIN
        e=F.data(root,n)
    finally:T.FIT,T.PIN=oldfit,oldpin
    e['parent']='corrected6157' if n in NEW else 'historical_e119';return e

def main():
    oldroot,newroot,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False)
    data=[load(oldroot,n) for n in OLD]+[load(newroot,n) for n in NEW];styles=('calendar_survival','factor_snapshot','factor_gru');results={s:[] for s in styles};B.write(out/'lock.json',dict(scope='expanded FIT-only whole-climate folds, historical e119 + new corrected6157 cases; no CAL/independent/acceptance',fit=[{k:e[k] for k in ('name','climate','building','parent','data_hash')} for e in data],source_sha256=T.sha(__file__),new_collector_sha256=NEW_COLLECTOR,new_view_sha256=NEW_VIEW,models=list(styles),epochs=12,thresholds=B.THRESHOLDS))
    print('expanded rows',sum(len(e['Ti']) for e in data),'events',sum(sum(z['kind']=='long' for z in e['events']) for e in data),flush=True)
    original=B.preds
    for fold in sorted({e['climate'] for e in data}):
        tr=[e for e in data if e['climate']!=fold];held=[e for e in data if e['climate']==fold];print('FOLD',fold,flush=True);d=out/fold;d.mkdir();base=None
        for s in styles:
            if s=='calendar_survival':model,logs=B.run_train(tr,s);base=model;B.preds=original
            else:model,logs=F.train_factor(tr,base,s.split('_')[-1]);B.preds=F.preds
            p,mu,std=model;np.savez_compressed(d/(s+'.npz'),**p,mean=mu,std=std);B.write(d/(s+'_training.json'),logs);rows=B.evaluate(held,s,model,base)
            for row in rows:row['parent']='corrected6157' if row['id'] in NEW else 'historical_e119'
            results[s]+=rows;B.write(d/(s+'_held.json'),dict(rows=rows,summary=B.summarize(rows)));print('HELD',fold,s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in B.summarize(rows).items()],flush=True)
    combined={s:dict(rows=rows,summary=B.summarize(rows),new_corrected=B.summarize([r for r in rows if r['parent']=='corrected6157']),historical=B.summarize([r for r in rows if r['parent']=='historical_e119'])) for s,rows in results.items()};B.write(out/'oof_results.json',combined);print('OOF_NEW_CORRECTED',[(s,[(k,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for k,v in x['new_corrected'].items()]) for s,x in combined.items()],flush=True)
if __name__=='__main__':main()
