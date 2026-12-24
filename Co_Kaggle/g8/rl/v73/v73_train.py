"""Finite actual-simulator mirrored parameter-space policy search for V73.

No simulator or role files are opened on import.  All learning uses real
closed-loop E/C/D and occupied-room tails from the approved FIT role only.
This is episodic reward-driven policy optimization (ES), not imitation,
hand-written policy fitting, or a supervised occupancy estimator.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import v73_model as model
import v73_metrics as M

FORMAT='v73-mirrored-real-return-fit-v1'
PARENT_SHA='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
TRAIN_VIEW_SHA='4595d313fef7169f1e74c05e0a7d4e3591c7431d1c47c9807c513fdbf08d76be'
FIT_IDS=('tr01','tr02','tr04','tr05','tr07','tr08','tr-transfer01','tr-transfer02')
ROUND_SPECS=(
    dict(round=0,cases=['tr01','tr02'],steps=432,directions=2,mask='heads',sigma=.08,lr=.015,seed=730700),
    dict(round=1,cases=['tr04','tr05'],steps=432,directions=2,mask='heads',sigma=.08,lr=.015,seed=730701),
    dict(round=2,cases=['tr07','tr08'],steps=432,directions=2,mask='all',sigma=.06,lr=.012,seed=730702),
    dict(round=3,cases=['tr-transfer01','tr-transfer02'],steps=432,directions=2,mask='all',sigma=.06,lr=.012,seed=730703),
)
LONG_STEPS=1152


def mirror_directions(seed,n,mask):
    mask=np.asarray(mask,dtype=bool)
    if mask.shape!=(model.PARAM_COUNT,) or not mask.any() or n<1:
        raise ValueError('bad mirrored perturbation contract')
    rng=np.random.default_rng(seed);v=np.zeros((n,model.PARAM_COUNT),dtype=float)
    v[:,mask]=rng.standard_normal((n,int(mask.sum())))
    return v


def centered_ranks(keys):
    """Low key is better. Exact ties receive the same centered rank."""
    n=len(keys)
    if n<2:raise ValueError('mirrored rank needs >=2 trials')
    order=sorted(range(n),key=lambda j:keys[j]);r=np.empty(n,float);at=0
    while at<n:
        end=at+1
        while end<n and keys[order[end]]==keys[order[at]]:end+=1
        rank=.5*(at+end-1)/(n-1)-.5
        for k in order[at:end]:r[k]=rank
        at=end
    return r


def es_update(theta,directions,paired_keys,sigma,lr,mask):
    """Rank-smoothed antithetic ES update, bounded parameter RMS step.

    Truly paired simulator trajectory keys, never surrogate scores, enter
    the update. Each +/− pair sees the same complete scenario/seed prefixes.
    Rank utility is safety-first and low is better. The update descends it.
    """
    v=model.validate_theta(theta);d=np.asarray(directions,dtype=float);mask=np.asarray(mask,dtype=bool)
    if (d.ndim!=2 or d.shape[1]!=model.PARAM_COUNT or len(d)<1 or len(paired_keys)!=2*len(d)
            or not np.isfinite(d).all() or mask.shape!=(model.PARAM_COUNT,) or not mask.any()
            or np.any(d[:,~mask]) or not math.isfinite(sigma) or sigma<=0 or not math.isfinite(lr) or lr<=0):
        raise ValueError('invalid ES inputs')
    ranks=centered_ranks(paired_keys)
    g=((ranks[0::2]-ranks[1::2])[:,None]*d).sum(axis=0)/(2.*len(d)*sigma)
    g[~mask]=0.;delta=-lr*g
    # Trust-bound the learning *step*, not the controller's actual physical
    # score or a room penalty. The learned output heads are separately tanh
    # bounded, and native safety remains external. Sigma/4 RMS limits abrupt
    # jumps away from the zero residual starting policy.
    rms=float(np.sqrt(np.mean(delta[mask]**2)));limit=sigma/4.
    if rms>limit:delta*=limit/rms
    result=model.validate_theta(v+delta)
    return result,{'rank_utilities':ranks.tolist(),'gradient_l2':float(np.linalg.norm(g)),
                   'actual_parameter_step_l2':float(np.linalg.norm(delta)),
                   'actual_parameter_step_rms':float(np.sqrt(np.mean(delta[mask]**2))),
                   'step_rms_limit':float(limit),'changed_parameter_count':int(np.count_nonzero(delta)),
                   'mask_parameter_count':int(mask.sum())}


def rank_key(summary):
    """Strict safety and joint resource constraints before measured loss.

    This is optimizer ranking, not a change to the official competition
    reward. Once safety and E/C constraints tie, actual equal-case mean
    official loss and worst occupied room choose the better trial. No
    arbitrary new comfort threshold or weighted bespoke penalty.
    """
    return (summary['storage_fail_cases'],summary['comfort_or_tail_fail_cases'],
            summary['worst_positive_room_peak_delta_K'],summary['total_tail_failures'],
            summary['worsened_mean_energy_carbon_components'],summary['worsened_case_energy_carbon_components'],
            summary['mean_loss'],summary['worst_actual_occupied_room_peak_K'])


def summarize(candidate,baseline,compare):
    if set(candidate)!=set(baseline) or not candidate:raise ValueError('incomplete paired FIT case set')
    rows=[];worst=0.;peak_increase=0.;bad_cases=0;bad_storage=0;tail_count=0;resource_cases=0
    openings=0
    for k in sorted(candidate):
        a,b=candidate[k],baseline[k]
        if a['split']!='train' or b['split']!='train':raise ValueError('non-FIT labels in optimizer')
        row=compare(a,b);rows.append(row)
        fail=row['strict_tail_failures'];tail_count+=len(fail)
        bad_storage+=int(not row['storage_guard_pass'])
        bad_cases+=int(bool(fail) or row['delta']['comfort']>0)
        resource_cases+=int(row['delta']['energy']>0)+int(row['delta']['carbon']>0)
        peak_increase=max([peak_increase]+[q['candidate']-q['baseline'] for q in fail if q['metric'] in ('worst_cold_K','worst_hot_K')])
        worst=max(worst,*[float(a[scope][metric]) for scope in ('room_tail','opening_tail') for metric in ('worst_cold_K','worst_hot_K')])
        openings+=int(a['complete_opening_windows'])
    keys=('loss','energy','carbon','comfort','total_raw_kwh')
    means={k:{'candidate':math.fsum(float(a[k]) for a in candidate.values())/len(candidate),
              'baseline':math.fsum(float(b[k]) for b in baseline.values())/len(baseline)} for k in keys}
    gap={k:v['candidate']-v['baseline'] for k,v in means.items()}
    changed=sum(r['changed_gateway_actions'] for r in rows)
    changed_cases=sum(r['changed_gateway_actions']>0 for r in rows)
    strict=bool(not bad_cases and not bad_storage and gap['energy']<0 and gap['carbon']<0 and gap['comfort']<=0 and gap['loss']<0 and changed_cases>=2 and openings>0)
    return {'cases':rows,'case_count':len(rows),'mean_terms':means,'mean_delta':gap,
            'mean_loss':means['loss']['candidate'],'relative_equal_case_loss_reduction':(-gap['loss']/means['loss']['baseline'] if means['loss']['baseline']>0 else None),
            'storage_fail_cases':bad_storage,'comfort_or_tail_fail_cases':bad_cases,
            'worst_positive_room_peak_delta_K':peak_increase,'total_tail_failures':tail_count,
            'worsened_mean_energy_carbon_components':int(gap['energy']>0)+int(gap['carbon']>0),
            'worsened_case_energy_carbon_components':resource_cases,'worst_actual_occupied_room_peak_K':worst,
            'actual_changed_gateway_actions':changed,'changed_cases':changed_cases,
            'complete_actual_opening_windows':openings,'strict_fit_joint_gate':strict,
            'scope':'actual FIT-only repeated closed-loop behavior, strict score/tails separate from learning ranks'}


def protocol_sources():
    here=Path(__file__).resolve().parent
    return {n:M.sha(here/n) for n in ('v73_train.py','v73_model.py','v73_overlay.py','build_v73.py','v73_eval.py','v73_metrics.py')}


def make_protocol(view,lock_path,template,zero_checkpoint,out):
    """Metadata-only registration, no simulator or non-FIT role access."""
    lock=M.read(lock_path)
    M.ensure(M.sha(view)==TRAIN_VIEW_SHA and lock['phase']=='train' and lock.get('purpose')=='train', 'wrong FIT role lock')
    M.ensure(set(lock['permitted_case_ids'])==set(FIT_IDS) and lock['max_steps']==LONG_STEPS and lock['theta_sha256'] is None,'FIT search lock must cover only registered FIT cases with variable training weights')
    M.ensure(lock['notebook_sha256']=={'v71':PARENT_SHA,'v73':M.sha(template)},'incorrect exact parent/template')
    v=model.load_checkpoint(zero_checkpoint,parent_sha256=PARENT_SHA);M.ensure(not np.any(v[model.HEAD_MASK]),'initial policy not zero-head')
    p={'format':FORMAT,'parent_sha256':PARENT_SHA,'template_sha256':M.sha(template),'train_view_sha256':M.sha(view),
       'fit_run_lock_sha256':M.sha(lock_path),'zero_checkpoint_sha256':M.sha(zero_checkpoint),'zero_theta_sha256':model.theta_digest(v),
       'source_sha256':protocol_sources(),'rounds':list(ROUND_SPECS),'long_fit_cases':list(FIT_IDS),'long_fit_steps':LONG_STEPS,
       'max_pilot_ticks':10*432,'max_all_prefix_ticks':len(ROUND_SPECS)*10*432,
       'max_long_fit_ticks':3*len(FIT_IDS)*LONG_STEPS,'max_fit_ticks_including_pilot':len(ROUND_SPECS)*10*432+3*len(FIT_IDS)*LONG_STEPS,
       'workers_max':3,'workers_default':2,'worker_lifetime':'one fresh process per trajectory, one BLAS/Numba thread',
       'pilot_stop':'stop if no actual changed actions across mirrored trials or all actual reward/safety rank directions tie; never replace cases or retry score-selected directions',
       'shortlist':'final ES-updated center and best actually evaluated trial of final round (distinct, no score-based cross-batch comparison); common all-eight 1152 FIT replay ranks both and exact V71; final selection later one-time separate CAL role',
       'calibration_gate':'only if long FIT has >=2 changed cases, complete opening, lower mean loss/E/C and no added storage faults; exact CAL checkpoint locks individually, no refit/retuning after CAL; full acceptance separate root permission only after strict CAL gate',
       'approval':'metadata-only protocol; root must explicitly approve exact lock+protocol and each pilot/continuation launch; no independent holdouts in FIT trainer'}
    if Path(out).exists():raise FileExistsError(out)
    M.write(out,p);return p


# Worker receives FIT-only view/approval; no calibration or acceptance path.
def _worker(job):
    from v73_eval import V73Evaluator
    args,case,steps,theta,variant,out=job
    e=V73Evaluator(args['repo'],args['view'],args['parent'],args['template'],lock_path=args['lock'],approved_lock_sha=args['lock_sha'],root_approved=True)
    return e.evaluate(theta,case,steps,variant=variant,requested_phase='train',out=out,trace=False)


def run_tasks(args,tasks,workers):
    if not 1<=workers<=3:raise ValueError('at most three single-thread FIT simulator workers')
    # Each fresh process resolves exactly one approved case/weight vector.
    # Avoid cached gin/custom occupancy modules across geometry cases.
    payload=[(args,t['case'],t['steps'],t['theta'],t['variant'],str(t['out'])) for t in tasks]
    result=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        futures=[pool.submit(_worker,z) for z in payload]
        # Fixed registered ordering, never choose by asynchronous finish.
        for t,f in zip(tasks,futures):
            q=f.result()
            expected_theta=model.theta_digest(t['theta']) if t['theta'] is not None else None
            expected_source=M.sha(args['parent'] if t['variant']=='v71' else args['template'])
            M.ensure(q['run_lock_sha256']==args['lock_sha'] and q['role_view_sha256']==TRAIN_VIEW_SHA
                     and q['scenario']==t['case'] and q['split']=='train' and q['variant']==t['variant']
                     and q['steps']==t['steps'] and q['source_sha256']==expected_source
                     and q['theta_sha256']==expected_theta,'FIT worker receipt differs from exact approved run lock / task')
            result.append(q);print(json.dumps({'label':t['label'],'case':t['case'],'loss':q['loss'],'steps':q['steps']}),flush=True)
    return result


def save_ckpt(path,theta,prov):
    if Path(path).exists():raise FileExistsError(path)
    M.write(path,model.checkpoint(theta,parent_sha256=PARENT_SHA,provenance=prov))


def run_round(args,theta,spec,out,workers):
    from v73_eval import compare_pair,compare_panel
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    mask=model.HEAD_MASK if spec['mask']=='heads' else np.ones(model.PARAM_COUNT,dtype=bool)
    d=mirror_directions(spec['seed'],spec['directions'],mask);tasks=[];trials=[]
    for i,di in enumerate(d):
        for sign in (1,-1):
            name=f'd{i:02d}-'+('plus' if sign==1 else 'minus')
            w=model.validate_theta(theta+sign*spec['sigma']*di)
            checkpoint=out/(name+'.json')
            save_ckpt(checkpoint,w,{'kind':'FIT mirrored trial','round':spec['round'],'direction':i,'sign':sign,'not_deployable':True})
            trials.append({'label':name,'theta':w,'path':str(checkpoint),'sha256':M.sha(checkpoint),'theta_sha256':model.theta_digest(w)})
    for c in spec['cases']:
        tasks.append(dict(label='v71',case=c,steps=spec['steps'],theta=None,variant='v71',out=out/'v71'/c))
    for t in trials:
        for c in spec['cases']:
            tasks.append(dict(label=t['label'],case=c,steps=spec['steps'],theta=t['theta'],variant='v73',out=out/t['label']/c))
    # Freeze all trial weights and case identities before the first result.
    M.write(out/'round_lock.json',{'spec':spec,'center_theta_sha256':model.theta_digest(theta),'trials':[{k:v for k,v in t.items() if k!='theta'} for t in trials],
           'direction_sha256':M.sha_bytes(d.astype('<f8').tobytes()),'case_order':spec['cases'],'actual_ticks':sum(t['steps'] for t in tasks)})
    receipt=run_tasks(args,tasks,workers);base={r['scenario']:r for t,r in zip(tasks,receipt) if t['label']=='v71'}
    summary=[]
    for tr in trials:
        candidate={r['scenario']:r for t,r in zip(tasks,receipt) if t['label']==tr['label']}
        compare_panel(list(candidate.values()),list(base.values()),M.read(args['lock']),expected_lock_sha=args['lock_sha'],require_complete=False)
        S=summarize(candidate,base,lambda a,b:compare_pair(a,b,expected_lock_sha=args['lock_sha']));summary.append({'label':tr['label'],'checkpoint':Path(tr['path']).name,'checkpoint_sha256':tr['sha256'],'theta_sha256':tr['theta_sha256'],'metrics':S,'rank_key':list(rank_key(S))})
    keys=[rank_key(q['metrics']) for q in summary]
    nxt,update=es_update(theta,d,keys,spec['sigma'],spec['lr'],mask)
    cp=out/'updated-center.json';save_ckpt(cp,nxt,{'kind':'actual FIT reward-driven ES updated center','round':spec['round'],'round_lock_sha256':M.sha(out/'round_lock.json'),'optimizer':update})
    best=min(summary,key=lambda q:(rank_key(q['metrics']),q['theta_sha256']))
    result={'round':spec['round'],'spec':spec,'summary':summary,'best_evaluated_trial':best,'updated_center_checkpoint':str(cp),'updated_center_sha256':M.sha(cp),'updated_theta_sha256':model.theta_digest(nxt),'update':update,
            'actual_changed_actions_total':sum(q['metrics']['actual_changed_gateway_actions'] for q in summary),'actual_ticks':sum(q['steps'] for q in tasks)}
    M.write(out/'round_result.json',result)
    return nxt,result


def run_long(args,theta,best,out,workers):
    from v73_eval import compare_pair,compare_panel
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    cands=[('updated-center',theta)]
    alt=model.load_checkpoint(best,parent_sha256=PARENT_SHA)
    if model.theta_digest(alt)!=model.theta_digest(theta):cands.append(('final-round-best-trial',alt))
    tasks=[];cps={}
    for c in FIT_IDS:tasks.append(dict(label='v71',case=c,steps=LONG_STEPS,theta=None,variant='v71',out=out/'v71'/c))
    for name,w in cands:
        cp=out/(name+'.json');save_ckpt(cp,w,{'kind':'FIT-trained frozen long replay candidate; not CAL selected'})
        cps[name]={'checkpoint':cp.name,'sha256':M.sha(cp),'theta_sha256':model.theta_digest(w)}
        for c in FIT_IDS:tasks.append(dict(label=name,case=c,steps=LONG_STEPS,theta=w,variant='v73',out=out/name/c))
    M.write(out/'long_lock.json',{'cases':list(FIT_IDS),'steps':LONG_STEPS,'checkpoints':cps,'actual_ticks':sum(t['steps'] for t in tasks)})
    receipt=run_tasks(args,tasks,workers);base={r['scenario']:r for t,r in zip(tasks,receipt) if t['label']=='v71'}
    rec=[]
    for name,w in cands:
        other={r['scenario']:r for t,r in zip(tasks,receipt) if t['label']==name}
        compare_panel(list(other.values()),list(base.values()),M.read(args['lock']),expected_lock_sha=args['lock_sha'],require_complete=True)
        z=summarize(other,base,lambda a,b:compare_pair(a,b,expected_lock_sha=args['lock_sha']));rec.append({'label':name,**cps[name],'metrics':z,'rank_key':list(rank_key(z))})
    best=min(rec,key=lambda q:(rank_key(q['metrics']),q['theta_sha256']))
    viable=[q['label'] for q in rec if q['metrics']['changed_cases']>=2 and q['metrics']['complete_actual_opening_windows']>0 and not q['metrics']['storage_fail_cases'] and all(q['metrics']['mean_delta'][k]<0 for k in ('loss','energy','carbon'))]
    result={'source':'all-eight FIT only measured long behavior','candidates':rec,'best_fit_research_checkpoint':best,'viable_for_separate_calibration_review':viable,'actual_ticks':sum(t['steps'] for t in tasks),'note':'no CAL/test unlocked or automatic promotion; root approves any next independent role and final choice.'}
    M.write(out/'long_fit_result.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('register');f.add_argument('--view',type=Path,required=True);f.add_argument('--lock',type=Path,required=True);f.add_argument('--template',type=Path,required=True);f.add_argument('--zero-checkpoint',type=Path,required=True);f.add_argument('--out',type=Path,required=True)
    for name in ('pilot','continue'):
        q=sub.add_parser(name);q.add_argument('--repo',type=Path,required=True);q.add_argument('--view',type=Path,required=True);q.add_argument('--parent',type=Path,required=True);q.add_argument('--template',type=Path,required=True);q.add_argument('--lock',type=Path,required=True);q.add_argument('--approved-lock-sha',required=True);q.add_argument('--protocol',type=Path,required=True);q.add_argument('--approved-protocol-sha',required=True);q.add_argument('--zero-checkpoint',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--workers',type=int,default=2);q.add_argument('--root-approved-run',action='store_true')
    a=p.parse_args()
    if a.command=='register':make_protocol(a.view,a.lock,a.template,a.zero_checkpoint,a.out);print(M.sha(a.out));return
    M.ensure(a.root_approved_run and M.sha(a.protocol)==a.approved_protocol_sha and M.sha(a.lock)==a.approved_lock_sha,'exact separately approved FIT protocol/lock required')
    P=M.read(a.protocol);M.ensure(P['format']==FORMAT and P['source_sha256']==protocol_sources() and P['fit_run_lock_sha256']==a.approved_lock_sha and P['train_view_sha256']==M.sha(a.view)==TRAIN_VIEW_SHA and P['parent_sha256']==M.sha(a.parent)==PARENT_SHA and P['template_sha256']==M.sha(a.template) and P['zero_checkpoint_sha256']==M.sha(a.zero_checkpoint),'source/input/lock changed')
    M.ensure(P['rounds']==list(ROUND_SPECS) and P['long_fit_cases']==list(FIT_IDS) and 1<=a.workers<=3,'protocol altered or unsafe worker count')
    args={k:str(getattr(a,k).resolve()) for k in ('repo','view','parent','template','lock')};args['lock_sha']=a.approved_lock_sha
    out=a.out.resolve()
    if a.command=='pilot':
        out.mkdir(parents=True,exist_ok=False)
        theta=model.load_checkpoint(a.zero_checkpoint,parent_sha256=PARENT_SHA)
        M.write(out/'training_run.json',{'protocol_sha256':a.approved_protocol_sha,'lock_sha256':a.approved_lock_sha,'phase':'FIT-only','workers':a.workers})
        theta,r=run_round(args,theta,ROUND_SPECS[0],out/'round0',a.workers)
        stopped=not r['actual_changed_actions_total'] or not r['update']['changed_parameter_count']
        M.write(out/'pilot_state.json',{'result_sha256':M.sha(out/'round0'/'round_result.json'),'center_sha256':r['updated_center_sha256'],'stopped_no_signal':bool(stopped),'state':'pilot_complete_wait_separate_root_continuation'})
        print(json.dumps({'pilot_complete':True,'stopped_no_signal':bool(stopped),'actual_changed_actions':r['actual_changed_actions_total'],'updated_theta_sha256':r['updated_theta_sha256']}));return
    head=M.read(out/'training_run.json');s=M.read(out/'pilot_state.json');M.ensure(head['protocol_sha256']==a.approved_protocol_sha and head['lock_sha256']==a.approved_lock_sha and not s['stopped_no_signal'] and M.sha(out/'round0'/'round_result.json')==s['result_sha256'],'wrong pilot or finite no-signal stop')
    cp=out/'round0'/'updated-center.json';M.ensure(M.sha(cp)==s['center_sha256'],'pilot parameter bytes changed');theta=model.load_checkpoint(cp,parent_sha256=PARENT_SHA)
    for spec in ROUND_SPECS[1:]:theta,r=run_round(args,theta,spec,out/f"round{spec['round']}",a.workers)
    b=out/'round3'/r['best_evaluated_trial']['checkpoint'];M.ensure(M.sha(b)==r['best_evaluated_trial']['checkpoint_sha256'],'final-round trial checkpoint changed')
    result=run_long(args,theta,b,out/'long-fit',a.workers)
    M.write(out/'fit_finished.json',{'long_fit_summary_sha256':M.sha(out/'long-fit'/'long_fit_result.json'),'calibration_candidates':result['viable_for_separate_calibration_review'],'no_calibration_started':True})

if __name__=='__main__':main()
