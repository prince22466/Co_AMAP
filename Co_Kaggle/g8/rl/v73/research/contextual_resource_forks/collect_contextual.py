"""Finite two-stage matched-state actual FIT data collection. No automatic fit.

Anchor first: exact native zero-head V71 trajectory with passive admissible
resource menu logger; must replicate historical V71 actual trajectory.
Select earliest eligible distinct day/state slots and seeded candidate
witnesses using only causal menu support, before ANY fork outcomes.
Separate approval of exact fork plan. One legal challenger at frozen state,
then native continuation to fixed horizon. No CAL/final role access.
"""
from __future__ import annotations
import argparse,concurrent.futures as cf,math,multiprocessing as mp,os,time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import v73_model as model
import v73_metrics as M
import v73_eval as E
HERE=Path(__file__).resolve().parent
CASES=('tr04','tr05','tr-transfer02','tr01')
STEPS=1152;MAX_STATES=2;MAX_CHOICES=2;ELIGIBLE_PREFIX=576;SAMPLE_SEED=731230
MIN_MEAN_GAIN=.001 # >=0.1% of ACTUAL post-intervention continuation loss
MIN_MEM=2*1024**3;MAX_EPISODES=len(CASES)*(1+MAX_STATES*MAX_CHOICES);MAX_TICKS=MAX_EPISODES*STEPS
FORMAT='v73-context-resource-forks-fit-v1'
TEMPLATE='24ff1114b586741fdc11aa6c4ce8c386b3742ee8a6b5fcbdb12fcaf024dbff17'
SOURCE_PINS=('collect_contextual.py','contextual_overlay.py','build_contextual_template.py','v73_model.py','v73_eval.py','v73_metrics.py','test_contextual.py')
def sources():return {k:M.sha(HERE/k) for k in SOURCE_PINS}
def available():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('cannot monitor memory')
def canonical(x):return M.sha_bytes(__import__('json').dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
class Collector(E.V73Evaluator):
    def __init__(self,*a,mode,plan,**kw):
        self.mode=mode;self.plan=plan;super().__init__(*a,**kw)
    def _policy(self,variant,theta,meta,spec):
        p=super()._policy(variant,theta,meta,spec)
        M.ensure(variant=='v73' and not p.actor._v73_active and not np.any(theta[model.HEAD_MASK]),'context collector must have zero learned heads')
        p.configure_contextual_fork(self.mode,self.plan)
        return p

def diag(r):
    return r['v73_actor_diagnostics']['policy.v73_diagnostics']

def load_receipt(folder):
    folder=Path(folder);r=M.read(folder/'receipt.json')
    M.ensure(M.sha(folder/'trace.npz')==r['trace_sha256'],'trace changed')
    return r

def job(payload):
    args,case,mode,plan,out=payload
    z=model.load_checkpoint(args['zero'],parent_sha256=E.V71_SHA)
    ev=Collector(args['repo'],args['view'],args['parent'],args['template'],lock_path=args['lock'],approved_lock_sha=args['lock_sha'],root_approved=True,mode=mode,plan=plan)
    r=ev.evaluate(z,case,STEPS,variant='v73',requested_phase='train',out=out,trace=True)
    M.ensure(r['scenario']==case and r['split']=='train' and r['steps']==STEPS and r['run_lock_sha256']==args['lock_sha'] and r['source_sha256']==TEMPLATE and r['theta_sha256']==model.theta_digest(z),'wrong actual contextual receipt')
    g=diag(r);M.ensure(g['mode']==mode and g['actual_action_sha256']==r['action_step_sha256'] and len(g['observation_sha256'])==STEPS,'actual logged prefix/history mismatch')
    return r

def batch(args,tasks,workers,progress):
    M.ensure(1<=workers<=3,'worker cap')
    pending={};iterator=iter(tasks);res={};reason=None;minimum=10**30
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        while True:
            while not reason and len(pending)<workers:
                a=available();minimum=min(a,minimum)
                if a<MIN_MEM:reason='memory guard stopped new launches';break
                t=next(iterator,None)
                if t is None:break
                case,mode,plan,out=t;f=pool.submit(job,(args,case,mode,plan,str(out)));pending[f]=t
            if not pending:break
            done,_=cf.wait(pending,timeout=10.,return_when=cf.FIRST_COMPLETED)
            a=available();minimum=min(minimum,a)
            if a<MIN_MEM:reason=reason or 'memory guard stopped new launches; active lanes drain'
            for f in done:
                t=pending.pop(f)
                try:r=f.result();res[str(t[3])]=r
                except Exception as e:
                    reason='fork/prefix/model/actual environment mismatch; no replacement, stop new launches';M.write(progress.with_name('error.json'),{'scope':'research run aborted','type':type(e).__name__,'message':str(e),'completed':len(res)})
                    continue
                guard=r['v71_storage_guard_report']
                if guard['fault_latched'] or guard['outstanding_unverified'] or int(guard['unverified_steps'])>0:
                    reason='actual storage guard fault/unverified, stop new launches and drain active lanes'
                print({'mode':t[1],'case':t[0],'completed':len(res),'actual_steps':r['steps']},flush=True)
            M.write(progress,{'requested':len(tasks),'complete':len(res),'reason':reason,'minimum_available_mem_bytes':minimum})
    M.ensure(not reason and len(res)==len(tasks),reason or 'incomplete trial')
    return res

def exact_native_parity(new,old,expected_old_sha):
    # Anchor logger and historical V71 have different run locks; don't
    # masquerade as same-lock variants. Verify identity of all actual
    # relevant scenario and trajectory values and historical receipt hash.
    M.ensure(old['split']=='train' and old['variant']=='v71' and old['source_sha256']==E.V71_SHA and old['steps']==STEPS,'wrong prior actual native anchor')
    keys=('scenario','split','steps','configured_steps','building_group','weather_group','climate_group','seed','occupancy_seed','convection_seed','role_view_sha256','config_sha256','input_sha256','building_metadata_digest','start','end',
          'actual_observation_occupancy_normalizer','current_room_occupancy_and_time_sha256','occupancy_and_time_sha256','actual_room_label_overlap_t_plus2_checks','action_step_sha256','action_sha256','reward_sha256','loss','energy','carbon','comfort','raw_kwh','total_raw_kwh','by_room','opening_by_room','opening_windows','room_tail','opening_tail','terminal_inventory','v71_storage_guard_report')
    same={k:new[k]==old[k] for k in keys};M.ensure(all(same.values()),'native logger changed actual trajectory')
    M.ensure(diag(new)['actual_intervention'] is None,'anchor actually intervened')
    return {'historical_native_receipt_sha256':expected_old_sha,'each_field_exact':same}

def public_anchor_data(folder):
    # Extract only past/public causal events and native emitted commands.
    # No actual outcome, room truth, future label or score is included.
    r=load_receipt(folder);g=diag(r)
    events=[]
    with np.load(folder/'trace.npz',allow_pickle=False) as t:
        cont=t['final_continuous_action'];disc=t['final_discrete_action']
        for ev in g['events']:
            step=int(ev['step'])
            events.append({**ev,'anchor_continuous_action':cont[step].tolist(),'anchor_discrete_action':disc[step].tolist()})
    return {'events':events,'event_days':g['event_days'],'observation_sha256':g['observation_sha256'],
            'actual_action_sha256':g['actual_action_sha256'],'native_anchor_receipt_sha256':M.sha(folder/'receipt.json')}

def select_plans(root):
    # Sampling opens ONLY the public causal menu/command artifact; no
    # actual reward, temperature, occupancy or other outcome file.
    plans=[]
    for case in CASES:
        folder=root/case;g=M.read(folder/'causal-menu.json')
        M.ensure(len(g['events'])<=MAX_STATES and len(set(g['event_days']))==len(g['events']),'invalid earliest distinct day slots')
        for ev in g['events']:
            step=int(ev['step']);M.ensure(0<=step<ELIGIBLE_PREFIX and ev['public_obs_sha256']==g['observation_sha256'][step] and ev['native_action_sha256']==g['actual_action_sha256'][step],'event not exact native prefix')
            options=sorted(ev['choices'],key=lambda x:x['candidate']);M.ensure(len({x['candidate'] for x in options})==len(options),'duplicate menu choice')
            seed=int.from_bytes(__import__('hashlib').sha256(f'{SAMPLE_SEED}:{case}:{step}:{ev["ahu"]}'.encode()).digest()[:8],'little')
            rng=np.random.default_rng(seed);picked=sorted(map(int,rng.choice(len(options),size=min(MAX_CHOICES,len(options)),replace=False)))
            for slot in picked:
                q=options[slot]
                plan={'case':case,'step':step,'ahu':ev['ahu'],'public_day':ev['public_day'],'incumbent':ev['incumbent'],'menu_sha256':ev['menu_sha256'],'decision_state_sha256':ev['decision_state_sha256'],
                      'candidate':q['candidate'],'bias':q['bias'],'expected_score_digest':q['expected_score_digest'],
                      'prefix_obs_sha256':g['observation_sha256'][:step+1],'prefix_action_sha256':g['actual_action_sha256'][:step],
                      'native_action_sha256':ev['native_action_sha256'],'anchor_continuous_action':ev['anchor_continuous_action'],'anchor_discrete_action':ev['anchor_discrete_action'],
                      'context':ev['context'],'resource_delta':q['resource_delta'],'sampling_seed':seed}
                M.ensure(E.actual_command_hash({'continuous_action':np.asarray(plan['anchor_continuous_action'],dtype=np.float32),'discrete_action':np.asarray(plan['anchor_discrete_action'],dtype=np.int32)})==plan['native_action_sha256'],'native recorded command differs')
                plans.append(plan)
    M.ensure(len(plans)<=MAX_EPISODES-len(CASES),'fork budget')
    return plans

def qualify(anchor,fork,plan,anchor_dir,fork_dir):
    keys=('scenario','split','steps','configured_steps','building_group','weather_group','climate_group','seed','occupancy_seed','convection_seed','role_view_sha256','run_lock_sha256','source_sha256','evaluator_source_sha256','config_sha256','input_sha256','building_metadata_digest','start','end','actual_observation_occupancy_normalizer','current_room_occupancy_and_time_sha256','occupancy_and_time_sha256','actual_room_label_overlap_t_plus2_checks')
    for k in keys:M.ensure(anchor[k]==fork[k],f'unpaired contextual actual outcome {k}')
    st=plan['step'];g=diag(fork);a=diag(anchor);ix=g['actual_intervention']
    M.ensure(ix is not None and ix['step']==st and ix['candidate']==plan['candidate'] and ix['menu_sha256']==plan['menu_sha256'] and ix['decision_state_sha256']==plan['decision_state_sha256']
            and ix['actual_unchanged_shared_plant_other_AHUs'] and ix['actual_valve_nonincrease_and_same_local_max']
            and g['observation_sha256'][:st+1]==a['observation_sha256'][:st+1] and g['actual_action_sha256'][:st]==a['actual_action_sha256'][:st],'prefix or actual intervention not exact')
    with np.load(Path(anchor_dir)/'trace.npz',allow_pickle=False) as x,np.load(Path(fork_dir)/'trace.npz',allow_pickle=False) as y:
        for k in ('decision_time','room_names','count_now','count_action','opening'):M.ensure(np.array_equal(x[k],y[k]),'actual exogenous label/time mismatch')
        for k in ('weighted_terms','room_temperature_K','reported_airflow_m3s','final_continuous_action','final_discrete_action'):
            M.ensure(np.array_equal(x[k][:st],y[k][:st]),f'actual pre-fork {k} difference')
        for t,r in ((x,anchor),(y,fork)):
            aa=t['final_continuous_action'];dd=t['final_discrete_action']
            M.ensure(aa.dtype==np.float32 and dd.dtype==np.int32 and np.isfinite(aa).all() and np.all(abs(aa)<=1.) and np.all((dd==0)|(dd==1)),'illegal actual emitted action trace')
            dig=[E.actual_command_hash({'continuous_action':a0,'discrete_action':d0}) for a0,d0 in zip(aa,dd)]
            M.ensure(dig==r['action_step_sha256'],'actual emitted command hash mismatch')
        M.ensure(ix['actual_action_sha256']==fork['action_step_sha256'][st] and ix['native_action_sha256']==anchor['action_step_sha256'][st] and ix['different']==(fork['action_step_sha256'][st]!=anchor['action_step_sha256'][st]),'actual intervention action trace mismatch')
        xloss=np.sum(x['weighted_terms'][st:],axis=0);yloss=np.sum(y['weighted_terms'][st:],axis=0)
        post=dict(zip(M.METRIC_KEYS,(yloss-xloss).tolist()));den=float(xloss.sum());reduction=float((xloss.sum()-yloss.sum())/den) if den>0 else None
    full={k:float(fork[k])-float(anchor[k]) for k in ('loss','energy','carbon','comfort','total_raw_kwh')}
    M.ensure([(q['day'],q['start_step'],q['actual_steps_recorded']) for q in anchor['opening_windows']]==[(q['day'],q['start_step'],q['actual_steps_recorded']) for q in fork['opening_windows']],'actual opening identity mismatch')
    opening=[q['start_step'] for q in anchor['opening_windows'] if q['start_step']>st and q['actual_steps_recorded']==M.OPENING_STEPS]
    tails=M.tails_no_worse(fork,anchor,0.0)
    x=fork['v71_storage_guard_report'];y=anchor['v71_storage_guard_report'];guard=bool(not x['fault_latched'] and not x['outstanding_unverified'] and x['unverified_steps']<=y['unverified_steps'])
    good=bool(ix['different'] and opening and reduction is not None and reduction>=MIN_MEAN_GAIN and full['energy']<0 and full['carbon']<0 and full['comfort']<=0 and full['total_raw_kwh']<=0 and not tails and guard)
    return {'case':plan['case'],'step':st,'candidate':plan['candidate'],'actual_intervention_different_gateway_action':ix['different'],'actual_complete_next_opening_steps':opening,
            'post_intervention_actual_term_sum_delta':post,'post_intervention_actual_loss_relative_reduction':reduction,
            'full_actual_score_delta':full,'strict_tail_failures':tails,'storage_guard_pass':guard,'qualified_meaningful_joint':good,
            'scope':'one matched-state resource decision; exact native continuation through fixed horizon and actual next complete opening; entire resulting trajectory effect'}

def read_historical_pins(path):
    z=M.read(path);M.ensure(set(z)==set(CASES),'historical anchor pin set');return z

def load_protocol(lock,protocol,expected_lock,expected_protocol):
    M.ensure(M.sha(lock)==expected_lock and M.sha(protocol)==expected_protocol,'exact root-approved metadata locks required')
    L=M.read(lock);P=M.read(protocol)
    M.ensure(P['format']==FORMAT and P['run_lock_sha256']==expected_lock and P['source_sha256']==sources() and P['template_sha256']==TEMPLATE and P['max_ticks']==MAX_TICKS
         and sorted(L['permitted_case_ids'])==sorted(CASES) and L['phase']=='train' and L['max_steps']==STEPS and L['theta_sha256']==P['zero_theta_sha256'],'wrong exact FIT protocol')
    return L,P

def args_for(a):
    return {**{k:str(getattr(a,k).resolve()) for k in ('repo','view','parent','template','zero','lock')},'lock_sha':a.approved_lock_sha}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for mode in ('register','anchors','forks'):
        q=sub.add_parser(mode)
        for k in ('view','parent','template','zero','lock','protocol','historical','historical_pins'):q.add_argument('--'+k.replace('_','-'),type=Path,required=True)
        if mode!='register':
            q.add_argument('--repo',type=Path,required=True);q.add_argument('--out',type=Path,required=True);q.add_argument('--workers',type=int,default=3);q.add_argument('--approved-lock-sha',required=True);q.add_argument('--approved-protocol-sha',required=True);q.add_argument('--root-approved-run',action='store_true')
        if mode=='forks':
            q.add_argument('--approved-plan-sha',required=True)
    a=p.parse_args()
    M.ensure(M.sha(a.view)==E.ROLE_PINS['train'][0] and M.sha(a.parent)==E.V71_SHA and M.sha(a.template)==TEMPLATE,'wrong exact causal FIT role/base/template')
    hist=read_historical_pins(a.historical_pins)
    for c in CASES:M.ensure(M.sha(a.historical/c/'receipt.json')==hist[c],'wrong pinned exposed native receipt')
    if a.cmd=='register':
        M.ensure(not a.lock.exists() and not a.protocol.exists(),'existing metadata lock')
        z=model.load_checkpoint(a.zero,parent_sha256=E.V71_SHA);M.ensure(not np.any(z[model.HEAD_MASK]),'not original zero')
        E.create_run_lock(a.view,E.ROLE_PINS['train'][0],'train',a.parent,a.template,a.lock,case_ids=CASES,max_steps=STEPS,checkpoint=a.zero,explicit_metadata_authorization=True)
        P={'format':FORMAT,'source_sha256':sources(),'run_lock_sha256':M.sha(a.lock),'role_sha256':M.sha(a.view),'template_sha256':TEMPLATE,'parent_sha256':M.sha(a.parent),'zero_checkpoint_sha256':M.sha(a.zero),'zero_theta_sha256':model.theta_digest(z),'historical_native_receipts':hist,
           'fit_cases':list(CASES),'max_states_per_case':MAX_STATES,'max_challengers_per_state':MAX_CHOICES,'sampling':'earliest eligible distinct public day (two max), only first 576 steps; seeded choice from actually selectable safe native menu candidates, without score/future labels',
           'sampling_seed':SAMPLE_SEED,'steps_each':STEPS,'max_episodes':MAX_EPISODES,'max_ticks':MAX_TICKS,'max_workers':3,'one_thread_per_worker':True,'memory_available_min_bytes':MIN_MEM,
           'qualification':'actual one-decision change; exact native prefix/state/menu/action/actual plant/other AHU invariant; same exogenous labels and actual next complete opening; actual loss reduction >=0.1% of matched post-intervention continuation; lower weighted E/C, D and raw total kWh nonincrease, zero strict per-room/opening×room tail regressions, no new storage fault',
           'min_meaningful_joint_contrasts':4,'min_distinct_layouts':2,'min_distinct_climates':2,'min_relative_post_intervention_loss_reduction':MIN_MEAN_GAIN,
           'stop':'no eligible support, exact native parity/prefix/state/decoded challenger mismatch, guard fault, memory guard; no retries by result, no other role, no learning absent positive support, no promotion',
           'approval':'metadata-only; separate explicit approval required for 4 anchor runs then exact frozen fork plan hash, no other jobs or fitting'}
        M.write(a.protocol,P);print(M.sha(a.lock),M.sha(a.protocol));raise SystemExit(0)
    M.ensure(a.root_approved_run,'no explicit root launch approval')
    L,P=load_protocol(a.lock,a.protocol,a.approved_lock_sha,a.approved_protocol_sha);M.ensure(P['historical_native_receipts']==hist and P['zero_checkpoint_sha256']==M.sha(a.zero),'frozen historical anchors/zero bytes changed')
    args=args_for(a);out=a.out.resolve()
    if a.cmd=='anchors':
        out.mkdir(parents=True,exist_ok=False)
        root=out/'anchors';tasks=[(c,'anchor',None,root/c) for c in CASES]
        batch(args,tasks,a.workers,out/'anchor-progress.json')
        parity={}
        for c in CASES:
            parity[c]=exact_native_parity(load_receipt(root/c),M.read(a.historical/c/'receipt.json'),hist[c])
            M.write(root/c/'causal-menu.json',public_anchor_data(root/c))
        M.write(out/'anchor-parity.json',parity)
        plans=select_plans(root);recipe={'protocol_sha256':a.approved_protocol_sha,'lock_sha256':a.approved_lock_sha,'native_anchor_sha256':{c:M.sha(root/c/'receipt.json') for c in CASES},'causal_menu_sha256':{c:M.sha(root/c/'causal-menu.json') for c in CASES},'plans':plans,'max_future_fork_ticks':len(plans)*STEPS,'no_outcome_selection':True,'no_fork_launch_approval_implied':True}
        M.write(out/'fork-plan.json',recipe);print('anchor exact parity, frozen future forks',len(plans),M.sha(out/'fork-plan.json'));raise SystemExit(0)
    file=out/'fork-plan.json';M.ensure(M.sha(file)==a.approved_plan_sha,'wrong exact approved fork plan')
    R=M.read(file);root=out/'anchors';M.ensure(R['protocol_sha256']==a.approved_protocol_sha and R['lock_sha256']==a.approved_lock_sha and R['plans']==select_plans(root) and R['native_anchor_sha256']=={c:M.sha(root/c/'receipt.json') for c in CASES} and R['causal_menu_sha256']=={c:M.sha(root/c/'causal-menu.json') for c in CASES},'frozen plan no longer exact')
    plans=R['plans'];M.ensure(len(plans)>0,'no eligible contrast, stop')
    tags=[(x['case'],f"t{x['step']}-a{x['ahu']}-j{x['candidate']}") for x in plans]
    M.ensure(len(set(tags))==len(tags) and (len(plans)+len(CASES))*STEPS<=MAX_TICKS,'scope exceeded')
    paths=[out/'forks'/c/t for c,t in tags];M.ensure(not (out/'forks').exists(),'fork replay already attempted')
    batch(args,[(x['case'],'fork',x,path) for x,path in zip(plans,paths)],a.workers,out/'fork-progress.json')
    rows=[qualify(load_receipt(root/x['case']),load_receipt(path),x,root/x['case'],path) for x,path in zip(plans,paths)]
    good=[x for x in rows if x['qualified_meaningful_joint']]
    climates={load_receipt(root/x['case'])['climate_group'] for x in good};layouts={load_receipt(root/x['case'])['building_group'] for x in good}
    sufficient=bool(len(good)>=4 and len(climates)>=2 and len(layouts)>=2)
    result={'scope':'actual FIT-only matched-state one-decision contrasts through complete next opening; no fit or promotion','actual_anchors':len(CASES),'actual_forks':len(rows),'actual_ticks':(len(rows)+len(CASES))*STEPS,'qualified':len(good),'qualified_layout_count':len(layouts),'qualified_climate_count':len(climates),'enough_support_for_separate_fit_review':sufficient,'rows':rows}
    M.write(out/'result.json',result);print('qualified',len(good),'independent FIT support for review?',sufficient)
