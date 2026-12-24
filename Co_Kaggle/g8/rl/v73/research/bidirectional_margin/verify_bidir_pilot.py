"""Recompute finite bidirectional FIT pilot from actual traces/receipts only.

No simulator, training rollout, or independent role loading. Data-only exact
optimizer and checkpoint verification, strict opening×room metrics.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import train_bidir_pilot as P
import v73_model as model
import v73_metrics as M
import v73_train as old
from v73_eval import compare_panel,compare_pair,actual_command_hash
HERE=Path(__file__).resolve().parent

def canonical(x):
 q=json.loads(json.dumps(x))
 for z in q['cases']:
    z['strict_tail_failures'].sort(key=lambda y:(y['scope'],y['metric'],y['candidate'],y['baseline']))
 return q

def trace_receipt(folder,r):
 p=folder/'trace.npz';M.ensure(M.sha(p)==r['trace_sha256'],'trace archive changed')
 with np.load(p,allow_pickle=False) as t:
    a=t['final_continuous_action'];d=t['final_discrete_action'];y=t['weighted_terms'];M.ensure(a.dtype==np.float32 and d.dtype==np.int32 and len(a)==len(d)==r['steps'] and np.isfinite(a).all() and np.all(abs(a)<=1.) and np.all((d==0)|(d==1)),'illegal actual trace command')
    ids=[actual_command_hash({'continuous_action':x,'discrete_action':z}) for x,z in zip(a,d)]
    M.ensure(ids==r['action_step_sha256'],'gateway command trace digest differs')
    M.ensure(y.shape==(r['steps'],3) and np.isfinite(y).all(),'actual term trace missing')
    for j,k in enumerate(M.METRIC_KEYS):
        s=0.
        for value in y[:,j]:s+=float(value)
        M.ensure(s/r['steps']==r[k],f'actual weighted loss component trace mismatch: {k}')
 return True

def verify(root,lock,protocol,zero):
 L=M.read(lock);F=M.read(protocol);pin=M.sha(lock);pro=M.sha(protocol)
 M.ensure(F['source_sha256']==P.source_pins() and F['run_lock_sha256']==pin and F['zero_checkpoint_sha256']==M.sha(zero),'frozen inputs differ')
 B=P.basis();d=P.directions();M.ensure(M.sha_bytes(B.astype('<f8').tobytes())==F['basis_sha256'] and M.sha_bytes(d.astype('<f8').tobytes())==F['direction_sha256'],'regenerated basis/directions differ')
 f=M.read(root/'run_freeze.json');n=M.read(root/'pilot_result.json');M.ensure(f['run_lock_sha256']==pin and f['protocol_sha256']==pro and f['max_actual_ticks']==P.MAX_TICKS,'preaction freeze changed')
 V=model.load_checkpoint(zero,parent_sha256=old.PARENT_SHA);bases={}
 count=0;actual_steps=0;matched={}
 for c in P.CASES:
    folder=root/'v71'/c;r=M.read(folder/'receipt.json');trace_receipt(folder,r);M.ensure(r['scenario']==c and r['split']=='train' and r['variant']=='v71' and r['run_lock_sha256']==pin and r['source_sha256']==old.PARENT_SHA and r['steps']==P.STEPS,'wrong native baseline')
    bases[c]=r;count+=1;actual_steps+=r['steps']
 trials=[]
 for i,q in enumerate(n['trials']):
    sign=1 if i%2==0 else -1;z=P.SIGMA*d[i//2]*sign;w=P.theta(z,V,B);cp=root/q['checkpoint']
    M.ensure(model.theta_digest(w)==q['theta_sha256']==model.theta_digest(model.load_checkpoint(cp,parent_sha256=old.PARENT_SHA)) and M.sha(cp)==q['checkpoint_sha256'],'trial frozen theta differs')
    pre=f['trials'][i];M.ensure(all(pre[k]==q[k] for k in ('label','latent','theta_sha256','checkpoint','checkpoint_sha256')),'trial proposal changed after run')
    cands={};pc={}
    for c in P.CASES:
        folder=root/q['label']/c;r=M.read(folder/'receipt.json');trace_receipt(folder,r)
        M.ensure(r['theta_sha256']==q['theta_sha256'] and r['scenario']==c and r['steps']==P.STEPS and r['immutable_selected_theta_checks']==P.STEPS and r['run_lock_sha256']==pin and r['split']=='train','wrong actual candidate')
        cands[c]=r;count+=1;actual_steps+=r['steps']
        pc[c]=P.compare_traces(folder,root/'v71'/c)
        exact=compare_pair(r,bases[c],expected_lock_sha=pin)
        M.ensure(pc[c]['changed_gateway_ticks']==exact['changed_gateway_actions'],'actual trace-diff vs receipt hashes mismatch')
    compare_panel(list(cands.values()),list(bases.values()),L,expected_lock_sha=pin,require_complete=True)
    s=old.summarize(cands,bases,lambda a,b:compare_pair(a,b,expected_lock_sha=pin))
    jj=P.objective(cands,bases);M.ensure(canonical(s)==canonical(q['metrics']) and jj==q['learning_return'] and pc==q['paired_actual_phase_terms'],'recorded actual FIT summary/objective differs')
    trials.append({'label':q['label'],'verified_theta_sha256':q['theta_sha256'],'changed_decisions':s['actual_changed_gateway_actions'],'strict_fit_joint_gate':s['strict_fit_joint_gate'],'learning_objective':jj['objective']})
 vals=[r['learning_objective'] for r in trials];dz,u=P.update(d,vals);theta=P.theta(dz,V,B);cp=root/n['updated_center_checkpoint']
 M.ensure(u==n['update'] and model.theta_digest(theta)==n['updated_theta_sha256']==model.theta_digest(model.load_checkpoint(cp,parent_sha256=old.PARENT_SHA)) and M.sha(cp)==n['updated_center_sha256'],'actual gradient/center checkpoint differs')
 M.ensure(count==n['actual_episodes']==28 and actual_steps==n['actual_ticks']==P.MAX_TICKS,'actual fixed budget mismatch')
 return {'scope':'data-only exact replay of registered bidirectional FIT pilot receipts+traces, no simulator or independent role access','actual_episodes':count,'actual_scored_legal_action_ticks':actual_steps,'verified_trials':trials,'updated_center_theta_sha256':model.theta_digest(theta),'updated_center_score_status':'not evaluated by this pilot','no_promotion':True}

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--lock',type=Path,default=HERE/'pilot-lock.json');p.add_argument('--protocol',type=Path,default=HERE/'pilot-protocol.json');p.add_argument('--zero',type=Path,default=HERE/'zero.json');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 r=verify(a.run,a.lock,a.protocol,a.zero);M.write(a.out,r);print(json.dumps(r,indent=2))
