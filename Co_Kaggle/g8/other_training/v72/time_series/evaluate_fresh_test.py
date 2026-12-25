"""One read of fresh ATL model-only diagnostic using exact previously frozen checkpoints.
No model refit, threshold selection, controller change or promotion.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'2')
import json,sys
from pathlib import Path
import train as T
import fit_oof as B
import fit_factorized as F
import fit_expanded as E
from resume_expanded import pred_lazy,load_model
IDS=('ca-new01','ca-new02','ca-new03');PIN='43c52ec3840110b57288827b9b656703c8a1b7b55c019964a8c32501f68b7e6c';COLLECTOR='b8166ca9be0364407a8729e9e50aa15232122b8de28383bd4c00a5930fe0f23e';VIEW='efb7dbe8d461e7b637dfcca10e2a87ee9501bb2976881cbdb7fec16442281fa7'

def main():
    root,model,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=False);T.require(T.sha(model/'checkpoint_lock.json')==PIN,'checkpoint freeze mismatch');lock=json.loads((model/'checkpoint_lock.json').read_text());T.require(T.sha(model/'fit_lock.json')==lock['fit_lock_sha256'],'fit lock mismatch')
    for k,v in lock['checkpoints'].items():T.require(T.sha(model/(k+'.npz'))==v,'checkpoint changed')
    test=[]
    for n in IDS:
        r=json.loads((root/n/'receipt.json').read_text());T.require(r['source_code_sha256']==COLLECTOR and r['registered_view_sha256']==VIEW and r['notebook_sha256']==E.NEW_PIN,'fresh test source mismatch');orig,op=T.CAL,T.PIN
        try:T.CAL=IDS;T.PIN=E.NEW_PIN;e=F.data(root,n)
        finally:T.CAL,T.PIN=orig,op
        test.append(e)
    T.require({e['climate'] for e in test}=={'atlanta'},'test leakage');base=load_model(model/'calendar_survival.npz');original=B.preds;results={}
    for k in ('calendar_survival','factor_snapshot','factor_gru'):
        m=load_model(model/(k+'.npz'));B.preds=original if k=='calendar_survival' else pred_lazy;rows=B.evaluate(test,k,m,base);results[k]=dict(rows=rows,summary=B.summarize(rows))
    B.write(out/'results.json',results);B.write(out/'receipt.json',dict(scope='fresh generated Atlanta model-only test; no refit/selection, no real-building or closed-loop claim',model_checkpoint_lock_sha256=PIN,test_view_sha256=VIEW,source_sha256=T.sha(__file__),test=[{k:e[k] for k in ('name','data_hash','climate','building')} for e in test],results_sha256=T.sha(out/'results.json')));print('FRESH_TEST',[(k,[(h,round(v['macro_AP'],4),round(v['macro_Brier'],5)) for h,v in x['summary'].items()]) for k,x in results.items()],flush=True)
if __name__=='__main__':main()
