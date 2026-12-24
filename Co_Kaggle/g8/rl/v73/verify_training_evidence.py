"""Recompute every V73 FIT rank/update and long-fit selection from actual receipts.

Data-only: imports no live evaluator environment, opens no CAL/acceptance role,
launches no simulator. Portable receipt path aliases preserve all numeric
values, actual action hashes and exact historical lock IDs; the publication
manifest records original-vs-portable file SHA-256 separately.
"""
from __future__ import annotations
import argparse,json,tarfile,tempfile
from pathlib import Path
import numpy as np
import v73_model as model
import v73_train as trainer
import v73_metrics as M
from v73_eval import compare_pair,compare_panel


def canonical_summary(x):
    # Receipt JSON is written with sorted dict keys.  Original in-process
    # TrajectoryMetrics room dictionaries instead follow first occupied-room
    # insertion order.  Tail failure collection is thus a set-like list whose
    # order can change on serialization; every scope, metric and exact value
    # must still match. No numeric tolerance or changed ranking.
    z=json.loads(json.dumps(x))
    for r in z['cases']:
        r['strict_tail_failures'].sort(key=lambda q:(q['scope'],q['metric'],q['candidate'],q['baseline']))
    return z


def verify(evidence,lock_path,protocol_path,zero_path):
    E=Path(evidence);L=M.read(lock_path);P=M.read(protocol_path);lock_sha=M.sha(lock_path)
    M.ensure(P['format']==trainer.FORMAT and P['fit_run_lock_sha256']==lock_sha and P['source_sha256']==trainer.protocol_sources() and P['zero_checkpoint_sha256']==M.sha(zero_path),'exact approved historical source/lock/checkpoint mismatch')
    M.ensure(P['train_view_sha256']==trainer.TRAIN_VIEW_SHA and L['phase']=='train' and L['theta_sha256'] is None,'non-FIT or wrong role')
    center=model.load_checkpoint(zero_path,parent_sha256=trainer.PARENT_SHA); verified=[];total_count=0;total_ticks=0;best_final=None
    for spec in trainer.ROUND_SPECS:
        folder=E/f"round{spec['round']}"; pin=M.read(folder/'round_lock.json');actual=M.read(folder/'round_result.json')
        M.ensure(pin['spec']==spec and pin['center_theta_sha256']==model.theta_digest(center),'round pre-action lock differs')
        mask=model.HEAD_MASK if spec['mask']=='heads' else np.ones(model.PARAM_COUNT,dtype=bool)
        ds=trainer.mirror_directions(spec['seed'],spec['directions'],mask)
        M.ensure(M.sha_bytes(ds.astype('<f8').tobytes())==pin['direction_sha256'],'mirrored direction pin mismatch')
        bases={c:M.read(folder/'v71'/c/'receipt.json') for c in spec['cases']};keys=[];metrics=[]
        total_count+=len(bases);total_ticks+=sum(q['steps'] for q in bases.values())
        for k,r in enumerate(actual['summary']):
            di=ds[k//2]; sign=1 if k%2==0 else -1; expected=model.validate_theta(center+sign*spec['sigma']*di)
            cp=folder/r['checkpoint'];w=model.load_checkpoint(cp,parent_sha256=trainer.PARENT_SHA)
            M.ensure(model.theta_digest(w)==model.theta_digest(expected)==r['theta_sha256']==pin['trials'][k]['theta_sha256'] and M.sha(cp)==r['checkpoint_sha256'],'actual trial checkpoint differs from predeclared mirror')
            other={c:M.read(folder/r['label']/c/'receipt.json') for c in spec['cases']}
            compare_panel(list(other.values()),list(bases.values()),L,expected_lock_sha=lock_sha,require_complete=False)
            s=trainer.summarize(other,bases,lambda a,b:compare_pair(a,b,expected_lock_sha=lock_sha))
            M.ensure(canonical_summary(s)==canonical_summary(r['metrics']) and list(trainer.rank_key(s))==r['rank_key'],'actual paired metrics or rank changed')
            keys.append(trainer.rank_key(s));metrics.append(s)
            total_count+=len(other);total_ticks+=sum(q['steps'] for q in other.values())
        nxt,upd=trainer.es_update(center,ds,keys,spec['sigma'],spec['lr'],mask)
        cp=folder/'updated-center.json';w=model.load_checkpoint(cp,parent_sha256=trainer.PARENT_SHA)
        M.ensure(model.theta_digest(nxt)==model.theta_digest(w)==actual['updated_theta_sha256'] and M.sha(cp)==actual['updated_center_sha256'] and upd==actual['update'],'actual ES gradient/update mismatch')
        best=min(actual['summary'],key=lambda x:(trainer.rank_key(x['metrics']),x['theta_sha256']))
        M.ensure(best==actual['best_evaluated_trial'],'best FIT rank differs')
        best_final=folder/best['checkpoint'];center=nxt
        verified.append({'round':spec['round'],'updated_theta_sha256':model.theta_digest(center),'verified_real_rank_utilities':upd['rank_utilities'],'changed_params':upd['changed_parameter_count'],'receipt_count':len(spec['cases'])*5,'actual_ticks':len(spec['cases'])*5*spec['steps']})
    F=E/'long-fit';z=M.read(F/'long_fit_result.json');base={c:M.read(F/'v71'/c/'receipt.json') for c in trainer.FIT_IDS};total_count+=len(base);total_ticks+=sum(q['steps'] for q in base.values())
    expected={'updated-center':model.theta_digest(center),'final-round-best-trial':model.theta_digest(model.load_checkpoint(best_final,parent_sha256=trainer.PARENT_SHA))}
    for r in z['candidates']:
        cp=F/r['checkpoint'];w=model.load_checkpoint(cp,parent_sha256=trainer.PARENT_SHA)
        M.ensure(model.theta_digest(w)==expected[r['label']]==r['theta_sha256'] and M.sha(cp)==r['sha256'],'long FIT candidate differs from trained/safety-ranked checkpoint')
        other={c:M.read(F/r['label']/c/'receipt.json') for c in trainer.FIT_IDS}
        compare_panel(list(other.values()),list(base.values()),L,expected_lock_sha=lock_sha,require_complete=True)
        s=trainer.summarize(other,base,lambda a,b:compare_pair(a,b,expected_lock_sha=lock_sha))
        M.ensure(canonical_summary(s)==canonical_summary(r['metrics']) and list(trainer.rank_key(s))==r['rank_key'],'long FIT metrics changed')
        total_count+=len(other);total_ticks+=sum(q['steps'] for q in other.values())
    best=min(z['candidates'],key=lambda q:(trainer.rank_key(q['metrics']),q['theta_sha256']))
    viable=[q['label'] for q in z['candidates'] if q['metrics']['changed_cases']>=2 and q['metrics']['complete_actual_opening_windows']>0 and not q['metrics']['storage_fail_cases'] and all(q['metrics']['mean_delta'][k]<0 for k in ('loss','energy','carbon'))]
    M.ensure(best==z['best_fit_research_checkpoint'] and viable==z['viable_for_separate_calibration_review'] and total_count==64 and total_ticks==44928,'inconsistent final FIT selection/receipt budget')
    return {'scope':'data-only exact FIT learning replay, no simulator or independent role access','verified_rounds':verified,'actual_receipt_count':total_count,'actual_scored_ticks':total_ticks,'selected_research_theta_sha256':best['theta_sha256'],'selected_checkpoint_sha256':best['sha256'],'selected_long_fit_label':best['label'],'viable_for_calibration':viable,'promotion':False}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--receipts',type=Path,required=True,help='portable FIT receipt archive OR extracted directory');p.add_argument('--lock',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--zero-checkpoint',type=Path,required=True);p.add_argument('--out',type=Path);a=p.parse_args()
 if a.receipts.is_dir():r=verify(a.receipts,a.lock,a.protocol,a.zero_checkpoint)
 else:
  with tempfile.TemporaryDirectory() as td:
   with tarfile.open(a.receipts,'r:gz') as f:
    # Python3.12 data filter avoids external symlinks, unsafe paths/devices.
    f.extractall(td,filter='data')
   r=verify(td,a.lock,a.protocol,a.zero_checkpoint)
 if a.out:M.write(a.out,r)
 print(json.dumps(r,indent=2))
if __name__=='__main__':main()
