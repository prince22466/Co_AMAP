"""Finite actual-return V73 bidirectional occupied-margin FIT pilot.

No simulator import at module load. Only explicitly locked FIT cases, actual
paired 96h trajectories. Continuous constraint surface for learning; exact
official scores and strict tails still decide any future qualification.
"""
from __future__ import annotations
import argparse,concurrent.futures as cf,math,multiprocessing as mp,os,time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import v73_model as model
import v73_metrics as M
import v73_train as old
from v73_eval import compare_pair,compare_panel,create_run_lock
HERE=Path(__file__).resolve().parent
FORMAT='v73-bidirectional-margin-actual-augmented-return-pilot/v1'
CASES=('tr01','tr02','tr04','tr-transfer02')
STEPS=1152;DIM=4;DIRECTIONS=3;BASIS_SEED=731220;DIR_SEED=731221;SIGMA=.35;LR=.5
PARAM_RMS_LIMIT=SIGMA/3.
MAX_TICKS=(1+2*DIRECTIONS)*len(CASES)*STEPS
SCALES={'loss':.00933966866419407,'peak_K':.4701995849609375,
        'adverse_fraction':.03302381809119651,'degree_K':.018235650476355517,'person_degree_K':.015420830877458}
CONSTRAINTS=('mean_energy','mean_carbon','worst_case_discomfort','worst_peak','worst_adverse_rate',
             'worst_degree_rate','worst_person_degree_rate','paired_loss_upper_se')
LAM=np.array([1.,1.,1.,0.,0.,0.,0.,0.]);RHO=.25
COUNTS=('cold_steps','hot_steps','over_1K','over_2K','over_5K')
PEAKS=('worst_cold_K','worst_hot_K')
TEMPLATE_SHA='4792264f12d754aa1f069bfd809f1f68d60fc4e25ef47288925a8bd5c7f34a91'
DIAGNOSIS_SHA='74dbe8e0fa358ee04013c37420119221396cbeec37b48ed4f93eea19a4a908b3'
MIN_MEM_BYTES=2*1024**3

def avg(v):return math.fsum(map(float,v))/len(v)
def basis():
    # Bias + one deterministic random context projection for each room-output.
    # Shared encoders and all AHU/plant resource heads remain EXACT zero-head
    # initialization bytes. Orthogonal on disjoint output columns.
    B=np.zeros((model.PARAM_COUNT,DIM),float)
    b=model.PARAM_SLICES['room_head.b'];w=model.PARAM_SLICES['room_head.W']
    rng=np.random.default_rng(BASIS_SEED)
    for j in range(2):
        B[b.start+j,2*j]=1.
        ids=w.start+np.arange(18)*2+j
        v=rng.standard_normal(18);B[ids,2*j+1]=v/np.linalg.norm(v)
    M.ensure(np.allclose(B.T@B,np.eye(DIM),atol=1.e-14,rtol=0),'basis not orthonormal')
    return B

def directions():
    rng=np.random.default_rng(DIR_SEED);q,r=np.linalg.qr(rng.standard_normal((DIM,DIM)))
    q*=np.where(np.diag(r)<0.,-1.,1.)
    return q[:,:DIRECTIONS].T*np.sqrt(DIM)

def theta(z,zero,B):
    v=np.asarray(z,dtype=float);M.ensure(v.shape==(DIM,) and np.isfinite(v).all(),'invalid latent parameter')
    a=model.validate_theta(zero+B@v);mask=np.any(B!=0.,axis=1)
    M.ensure(np.array_equal(a[~mask],zero[~mask]),'resource/encoder weights changed')
    return a

def peak_rate_constraints(a,b):
    # Every actual occupied room in whole horizon, opening window aggregate,
    # and individual actual first-opening window. Exact matching is required.
    peaks=[];degree=[];person=[];duration=[]
    def group(aa,bb):
        M.ensure(set(aa)==set(bb),'mismatched occupied room identity')
        if not aa:return
        counts={k:[] for k in COUNTS};exposure=0.
        for key in sorted(aa):
            x,y=aa[key],bb[key]
            n=float(y['occupied_room_steps']);p=float(y['occupied_person_steps'])
            M.ensure(n==float(x['occupied_room_steps']) and p==float(x['occupied_person_steps']),'mismatched actual exposure')
            if n<=0:continue
            exposure+=n
            for k in PEAKS:peaks.append((float(x[k])-float(y[k]))/SCALES['peak_K'])
            for k in COUNTS:counts[k].append(max(0.,float(x[k])-float(y[k])))
            degree.append((float(x['degree_minutes'])-float(y['degree_minutes']))/(5*n*SCALES['degree_K']))
            if p>0:person.append((float(x['person_degree_minutes'])-float(y['person_degree_minutes']))/(5*p*SCALES['person_degree_K']))
        if exposure:
            duration.extend(math.fsum(counts[k])/exposure/SCALES['adverse_fraction'] for k in COUNTS)
    for scope in ('by_room','opening_by_room'):group(a[scope],b[scope])
    M.ensure(len(a['opening_windows'])==len(b['opening_windows']),'actual opening mismatch')
    for x,y in zip(a['opening_windows'],b['opening_windows']):
        M.ensure((x['day'],x['start_step'],x['actual_steps_recorded'])==(y['day'],y['start_step'],y['actual_steps_recorded']),'actual opening alignment mismatch')
        group(x['by_room'],y['by_room'])
    # Duration uses *positive* increments within each actual room, weighted by
    # exact occupied exposure, to avoid one count in a single sparse room
    # lexically dominating all cost. Peaks/degrees retain worst room. Strict
    # no-new count/peak/degree on every room is unchanged outside optimizer.
    return dict(peak=max(peaks,default=0.),duration=max(duration,default=0.),degree=max(degree,default=0.),person=max(person,default=0.))

def objective(c,b):
    M.ensure(set(c)==set(b) and bool(c),'missing paired return')
    M.ensure(all(c[k]['split']==b[k]['split']=='train' for k in c),'non-FIT labels in optimizer')
    ids=sorted(c);delta={x:[(float(c[k][x])-float(b[k][x]))/SCALES['loss'] for k in ids] for x in ('loss','energy','carbon','comfort')}
    tail=[peak_rate_constraints(c[k],b[k]) for k in ids]
    se=float(np.std(delta['loss'],ddof=1)/math.sqrt(len(ids))) if len(ids)>1 else 0.
    g=np.array([avg(delta['energy']),avg(delta['carbon']),max(delta['comfort']),max(t['peak'] for t in tail),
                max(t['duration'] for t in tail),max(t['degree'] for t in tail),max(t['person'] for t in tail),avg(delta['loss'])+se])
    penalty=(np.maximum(0.,LAM+RHO*g)**2-LAM**2)/(2*RHO)
    j=avg(delta['loss'])+float(np.sum(penalty))
    M.ensure(np.isfinite(g).all() and math.isfinite(j),'invalid actual-return constraint objective')
    return {'objective':j,'official_mean_loss_delta_normalized':avg(delta['loss']),'constraints':{k:float(v) for k,v in zip(CONSTRAINTS,g)},
            'PHR_terms':{k:float(v) for k,v in zip(CONSTRAINTS,penalty)},'paired_case_loss_deltas_normalized':delta['loss'],
            'paired_loss_standard_error':se,'case_tail_constraints':dict(zip(ids,tail)),
            'scope':'continuous measured FIT optimization only; exact promotion gate unchanged; empirical SE is a risk regularizer, not a population confidence interval'}

def update(d,values):
    q=np.asarray(values,dtype=float);M.ensure(q.shape==(2*DIRECTIONS,) and np.isfinite(q).all(),'invalid mirrored actual objectives')
    g=((q[0::2]-q[1::2])[:,None]*d).sum(axis=0)/(2*DIRECTIONS*SIGMA)
    dz=-LR*g;rms=float(np.linalg.norm(dz)/np.sqrt(DIM))
    if rms>PARAM_RMS_LIMIT:dz*=PARAM_RMS_LIMIT/rms
    return dz,{'latent_gradient':g.tolist(),'latent_rms_step':float(np.linalg.norm(dz)/np.sqrt(DIM)),
               'latent_step':dz.tolist(),'actual_mirrored_objective_differences':(q[0::2]-q[1::2]).tolist()}

def source_pins():
    names=('train_bidir_pilot.py','v73_model.py','v73_overlay.py','build_v73.py','v73_eval.py','v73_metrics.py','v73_train.py','test_v73_bidir.py','test_bidir_optimizer.py')
    return {n:M.sha(HERE/n) for n in names}

def metadata_protocol(view,parent,template,zero,lock_path,out):
    M.ensure(M.sha(view)==old.TRAIN_VIEW_SHA and M.sha(parent)==old.PARENT_SHA and M.sha(template)==TEMPLATE_SHA,'wrong FIT role, parent or research template')
    lock=M.read(lock_path);M.ensure(lock['phase']=='train' and sorted(lock['permitted_case_ids'])==sorted(CASES) and lock['max_steps']==STEPS and lock['theta_sha256'] is None,'wrong four-case pilot lock')
    M.ensure(lock['notebook_sha256']=={'v71':old.PARENT_SHA,'v73':TEMPLATE_SHA},'wrong template lock')
    v=model.load_checkpoint(zero,parent_sha256=old.PARENT_SHA);M.ensure(not np.any(v[model.HEAD_MASK]),'wrong safe zero start')
    p={'format':FORMAT,'role_sha256':M.sha(view),'parent_sha256':M.sha(parent),'template_sha256':TEMPLATE_SHA,
       'zero_checkpoint_sha256':M.sha(zero),'zero_theta_sha256':model.theta_digest(v),'run_lock_sha256':M.sha(lock_path),'source_sha256':source_pins(),
       'old_fit_diagnosis_sha256':DIAGNOSIS_SHA,'fit_cases':list(CASES),'case_assignment':'two Fairbanks-family, two Phoenix-family including one transfer; metadata only; fixed four cases before results',
       'steps_each':STEPS,'native_controls':len(CASES),'mirrored_directions':DIRECTIONS,'latent_dimension':DIM,'basis_seed':BASIS_SEED,'direction_seed':DIR_SEED,
       'basis_sha256':M.sha_bytes(basis().astype('<f8').tobytes()),'direction_sha256':M.sha_bytes(directions().astype('<f8').tobytes()),
       'room_only':'shared existing room output W/b, fixed encoders; resource output heads all zero, native recovery unchanged',
       'sigma':SIGMA,'lr':LR,'rms_trust_limit':PARAM_RMS_LIMIT,'scales':SCALES,'PHR_lambda_initial':LAM.tolist(),'PHR_rho':RHO,'constraint_order':list(CONSTRAINTS),
       'continuous_objective':'actual normalized paired equal-case official loss delta + PHR inequalities; signed mean E/C, worst case D, worst measured room/opening peaks, exposure-weighted positive count-rate increments by scope, worst room/opening degree/person degree increments, positive paired loss mean+SE. No score suppression or relaxed strict gate.',
       'requested_max_new_episodes':28,'requested_max_ticks':MAX_TICKS,'max_workers':3,'one_thread_per_worker':True,'memory_available_min_bytes':MIN_MEM_BYTES,
       'trace':'actual final gateway action/reward and passive occupancy/temperature labels from exact evaluator, FIT only; no runtime labels; do not infer isolated action causality',
       'stop':'no signal, unsafe memory, unpaired/provenance errors, baseline/candidate new storage faults; no retries by score. No extra center run or continuation without explicit separate approval.',
       'review':'only review expansion if >=2 cases changed across pilot and at least one actual trial lowers aggregate official loss, E and C; exact strict per-room gate still checked. No CAL/acceptance access or promotion from pilot.',
       'approval':'metadata only; launch requires exact root-reviewed lock/protocol hashes'}
    M.write(out,p);return p

def available_mem():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('cannot monitor free memory')

def worker(job):
    from v73_eval import V73Evaluator
    args,t=job
    e=V73Evaluator(args['repo'],args['view'],args['parent'],args['template'],lock_path=args['lock'],approved_lock_sha=args['lock_sha'],root_approved=True)
    return e.evaluate(t['weights'],t['case'],STEPS,variant=t['variant'],requested_phase='train',out=t['out'],trace=True)

def validate_receipt(q,t,args,lock):
    M.ensure(q['run_lock_sha256']==args['lock_sha'] and q['role_view_sha256']==old.TRAIN_VIEW_SHA and q['split']=='train'
       and q['variant']==t['variant'] and q['scenario']==t['case'] and q['steps']==STEPS
       and q['source_sha256']==lock['notebook_sha256'][t['variant']] and q['evaluator_source_sha256']==lock['source_sha256']
       and q['theta_sha256']==(model.theta_digest(t['weights']) if t['weights'] is not None else None)
       and q['trace_sha256']==M.sha(Path(t['out'])/'trace.npz'),'actual FIT receipt does not match frozen task')

def batch(args,tasks,workers,lock,out,baseline=None):
    M.ensure(1<=workers<=3,'worker cap')
    results={};queued=iter(tasks);pending={};min_available=10**30;stop=None
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        while True:
            while not stop and len(pending)<workers:
                avail=available_mem();min_available=min(min_available,avail)
                if avail<MIN_MEM_BYTES:stop='unsafe_memory_before_next_launch';break
                t=next(queued,None)
                if t is None:break
                f=pool.submit(worker,(args,t));pending[f]=t
            if not pending:break
            done,_=cf.wait(pending,timeout=10.,return_when=cf.FIRST_COMPLETED)
            avail=available_mem();min_available=min(min_available,avail)
            if avail<MIN_MEM_BYTES:stop=stop or 'unsafe_memory_during_worker'
            for f in done:
                t=pending.pop(f);q=f.result();validate_receipt(q,t,args,lock);results[(t['label'],t['case'])]=q
                if baseline is not None:
                    pair=compare_pair(q,baseline[t['case']],expected_lock_sha=args['lock_sha'])
                    if not pair['storage_guard_pass']:stop=stop or 'new_storage_fault'
                else:
                    if q['v71_storage_guard_report']['fault_latched'] or q['v71_storage_guard_report']['outstanding_unverified']:
                        stop=stop or 'native_baseline_storage_fault'
                print({'label':t['label'],'case':t['case'],'loss':q['loss'],'available_mem_GiB':avail/(1024**3)},flush=True)
            M.write(out/'progress.json',{'completed':len(results),'requested':len(tasks),'minimum_memory_available_bytes':min_available,'stopped_reason':stop})
    M.ensure(not stop and len(results)==len(tasks),f'abort: {stop or "incomplete task budget"}')
    return results

def compare_traces(candidate_path,baseline_path):
    with np.load(Path(candidate_path)/'trace.npz',allow_pickle=False) as a,np.load(Path(baseline_path)/'trace.npz',allow_pickle=False) as b:
        for k in ('decision_time','count_now','count_action','room_names','opening'):M.ensure(np.array_equal(a[k],b[k]),'paired trace timing/occupancy mismatch')
        changed=np.any(a['final_continuous_action'].view(np.uint32)!=b['final_continuous_action'].view(np.uint32),axis=1)|np.any(a['final_discrete_action']!=b['final_discrete_action'],axis=1)
        V=a['weighted_terms']-b['weighted_terms'];op=a['opening'].astype(bool);st=np.flatnonzero(op);pre=np.arange(len(op))<(int(st[0]) if len(st) else len(op))
        return {'first_changed_gateway_tick':int(np.flatnonzero(changed)[0]) if changed.any() else None,
                'changed_gateway_ticks':int(changed.sum()),'phases':{name:{'steps':int(m.sum()),'actual_weighted_term_delta_sum':dict(zip(M.METRIC_KEYS,V[m].sum(axis=0).tolist()))} for name,m in [('before_first_recorded_opening',pre),('actual_opening_windows',op),('after_first_opening_other',~(pre|op))]},
                'scope':'paired actual trajectory phases, not isolated causal attribution to individual actions'}

def run(args,lock,p,zero,out,workers):
    out.mkdir(parents=True,exist_ok=False);B=basis();d=directions();cp=[];tasks=[]
    for c in CASES:tasks.append({'label':'v71','case':c,'variant':'v71','weights':None,'out':str(out/'v71'/c)})
    center=np.zeros(DIM);trials=[]
    for i,di in enumerate(d):
        for sign in (1,-1):
            z=center+SIGMA*di*sign;w=theta(z,zero,B);name=f'd{i:02d}-'+('plus' if sign==1 else 'minus');path=out/(name+'.json')
            old.save_ckpt(path,w,{'kind':'bidirectional-margin FIT-only mirrored latent trial','latent':z.tolist(),'direction':i,'sign':sign})
            trials.append({'label':name,'latent':z.tolist(),'checkpoint':path.name,'checkpoint_sha256':M.sha(path),'theta_sha256':model.theta_digest(w)})
            for case in CASES:tasks.append({'label':name,'case':case,'variant':'v73','weights':w,'out':str(out/name/case)})
    M.ensure(len(tasks)*STEPS==MAX_TICKS,'budget changed')
    M.write(out/'run_freeze.json',{'protocol_sha256':args['protocol_sha'],'run_lock_sha256':args['lock_sha'],'basis_sha256':p['basis_sha256'],'direction_sha256':p['direction_sha256'],'tasks':[{k:v for k,v in t.items() if k not in ('weights','out')} for t in tasks],'trials':trials,'max_actual_ticks':MAX_TICKS,'workers':workers})
    r0=batch(args,tasks[:len(CASES)],workers,lock,out,None);b={c:r0['v71',c] for c in CASES}
    r1=batch(args,tasks[len(CASES):],workers,lock,out,b)
    results=[];action_cases=set()
    for tr in trials:
        n=tr['label'];c={k:r1[n,k] for k in CASES}
        compare_panel(list(c.values()),list(b.values()),lock,expected_lock_sha=args['lock_sha'],require_complete=True)
        s=old.summarize(c,b,lambda x,y:compare_pair(x,y,expected_lock_sha=args['lock_sha']))
        action_cases.update(q['scenario'] if 'scenario' in q else k for k,q in zip(sorted(CASES),s['cases']) if q['changed_gateway_actions']>0)
        z=objective(c,b);st={k:sum(int(q.get('v73_actor_diagnostics',{}).get('policy.v73_statistics',{}).get(k,0)) for q in c.values()) for k in sorted({k for q in c.values() for k in q.get('v73_actor_diagnostics',{}).get('policy.v73_statistics',{})})}
        phases={k:compare_traces(out/n/k,out/'v71'/k) for k in CASES}
        results.append({**tr,'metrics':s,'learning_return':z,'target_and_resource_counters':st,'paired_actual_phase_terms':phases})
    vals=[r['learning_return']['objective'] for r in results];dz,info=update(d,vals)
    new=theta(dz,zero,B);path=out/'updated-center.json';old.save_ckpt(path,new,{'kind':'actual closed-loop continuous constraint ES pilot center, not independently evaluated','latent':dz.tolist(),'optimizer':info})
    best=min(results,key=lambda q:(q['learning_return']['objective'],q['theta_sha256']))
    qualifying=[r['label'] for r in results if all(r['metrics']['mean_delta'][k]<0. for k in ('loss','energy','carbon'))]
    strict=[r['label'] for r in results if r['metrics']['strict_fit_joint_gate']]
    actions=sum(r['metrics']['actual_changed_gateway_actions'] for r in results);du=bool(np.any(dz!=0))
    M.write(out/'pilot_result.json',{'scope':'FIT-only actual long pilot, no independent evaluation or promotion','actual_episodes':len(tasks),'actual_ticks':len(tasks)*STEPS,'updated_center_checkpoint':path.name,'updated_center_sha256':M.sha(path),'updated_theta_sha256':model.theta_digest(new),'update':info,'trials':results,'best_learning_trial':best['label'],'actual_changed_gateway_actions':actions,'actual_changed_case_ids':sorted(action_cases),'trials_lower_mean_loss_energy_carbon':qualifying,'strict_fit_joint_gate_trials':strict,'no_cal_or_final_access':True,'center_unscored':True,'continue_review_signal':bool(actions and du and len(action_cases)>=2 and qualifying)})
    return best['label'],actions,qualifying,strict

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for c in ('register','pilot'):
        t=sub.add_parser(c)
        for k in ('view','parent','template','zero','lock','protocol'):t.add_argument('--'+k,type=Path,required=True)
        if c=='pilot':
            t.add_argument('--repo',type=Path,required=True);t.add_argument('--out',type=Path,required=True);t.add_argument('--workers',type=int,default=3);t.add_argument('--approved-lock-sha',required=True);t.add_argument('--approved-protocol-sha',required=True);t.add_argument('--root-approved-run',action='store_true')
    a=p.parse_args()
    if a.cmd=='register':
        M.ensure(not a.lock.exists() and not a.protocol.exists(),'metadata lock already registered')
        create_run_lock(a.view,old.TRAIN_VIEW_SHA,'train',a.parent,a.template,a.lock,case_ids=CASES,max_steps=STEPS,explicit_metadata_authorization=True)
        metadata_protocol(a.view,a.parent,a.template,a.zero,a.lock,a.protocol);print(M.sha(a.lock),M.sha(a.protocol));return
    M.ensure(a.root_approved_run and M.sha(a.lock)==a.approved_lock_sha and M.sha(a.protocol)==a.approved_protocol_sha and 1<=a.workers<=3,'no exact root approval')
    P=M.read(a.protocol);L=M.read(a.lock)
    M.ensure(P['format']==FORMAT and P['run_lock_sha256']==a.approved_lock_sha and P['source_sha256']==source_pins() and P['role_sha256']==M.sha(a.view)==old.TRAIN_VIEW_SHA
       and P['parent_sha256']==M.sha(a.parent)==old.PARENT_SHA and P['template_sha256']==M.sha(a.template)==TEMPLATE_SHA and P['zero_checkpoint_sha256']==M.sha(a.zero)
       and sorted(L['permitted_case_ids'])==sorted(CASES) and L['phase']=='train' and P['requested_max_ticks']==MAX_TICKS and P['fit_cases']==list(CASES),'approved protocol/pins mismatch')
    v=model.load_checkpoint(a.zero,parent_sha256=old.PARENT_SHA);M.ensure(model.theta_digest(v)==P['zero_theta_sha256'] and not np.any(v[model.HEAD_MASK]),'wrong zero start')
    args={k:str(getattr(a,k).resolve()) for k in ('repo','view','parent','template','lock')};args.update(lock_sha=a.approved_lock_sha,protocol_sha=a.approved_protocol_sha)
    t0=time.monotonic();z=run(args,L,P,v,a.out.resolve(),a.workers);print({'pilot_complete':z,'wall_seconds':time.monotonic()-t0},flush=True)
if __name__=='__main__':main()
