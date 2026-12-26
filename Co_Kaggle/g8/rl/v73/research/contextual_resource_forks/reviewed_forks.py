"""Additional independently reviewed FIT fork guard/evidence phase.

Uses immutable logger template, original anchor lock/protocol and exact
already-frozen five-plan file. No changed intervention selection, menu,
state, reward/scoring, or horizon. Extra pre-step storage veto and passive
post-step recirculation evidence; separately root-approved reviewed lock.
"""
from __future__ import annotations
import argparse,concurrent.futures as cf,multiprocessing as mp,os,re
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import collect_contextual as C
import v73_eval as E
import v73_metrics as M
import v73_model as model
HERE=Path(__file__).resolve().parent
ANCHOR_LOCK='d7c65580064fd6cfd32e78a7b7ba059a5dd350fb536131ae5b43708bd7922595'
ANCHOR_PROTOCOL='318cee15ae74ca322a1259052ae36001d9dd5e17ff326eef0484427eb6e0c1a7'
PLAN_SHA='fe68ad3a241f7a36debb347a8359a98ef3b8e3245e099db4fe3572b437531a95'
PARITY_SHA='12034709e39f1dced885b6d7562fd4337b76b4b4491f6cd8350224799899c272'
STEPS=1152;MAX_FORKS=5;MAX_WORKERS=2
FILES=('smart_buildings/evaluate.py','smart_buildings/smart_control/simulator/vav.py',
       'smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py',
       'smart_buildings/smart_control/simulator/air_handler.py','smart_buildings/smart_control/simulator/hvac_floorplan_based.py',
       'smart_buildings/smart_control/environment/environment.py','smart_buildings/smart_control/environment/hybrid_action_environment.py',
       'smart_buildings/smart_control/utils/bounded_action_normalizer.py')
PLAN_KEYS={'case','step','ahu','public_day','incumbent','menu_sha256','decision_state_sha256','candidate','bias','expected_score_digest',
    'prefix_obs_sha256','prefix_action_sha256','native_action_sha256','anchor_continuous_action','anchor_discrete_action','context','resource_delta','sampling_seed'}
CONTEXT_KEYS={'current_K','idle_K','gain','memory','sigma_K','native_inferred_vacant','real_low_K','real_high_K','outside_K',
              'actual_tank_K','flow_cap','public_headcount','hour','incumbent_resource_features','native_cost','native_safe_margin_K'}

def norm_native(x,lo=0.,hi=1.):
    # EXACT published V71 scalar mirror: native protobuf continuous_value f32.
    return float(np.float32(((np.float32(x)-(-1.0))/2.0)*(hi-lo)+lo))
def digest_hex(v):return isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)
def plan_tag(p):return f"{p['case']}/t{p['step']}-a{p['ahu']}-j{p['candidate']}"
def review_source_pins():
    return {**C.sources(),'reviewed_forks.py':M.sha(__file__),'test_reviewed_forks.py':M.sha(HERE/'test_reviewed_forks.py')}
def repo_data(repo):return Path(repo)/'Co_Kaggle/g8/competition_material/Data'
def source_proof(repo):
    d=repo_data(repo)
    return {n:M.sha(d/n) for n in FILES}

def validate_plans(R):
    plans=R['plans'];M.ensure(len(plans)==MAX_FORKS and R['max_future_fork_ticks']==MAX_FORKS*STEPS and R['no_outcome_selection'],'actual frozen five-plan scope')
    M.ensure(set(R['native_anchor_sha256'])==set(C.CASES) and set(R['causal_menu_sha256'])==set(C.CASES),'anchor set mismatch')
    states={};tags=set()
    for p in plans:
        M.ensure(set(p)==PLAN_KEYS and set(p['context'])==CONTEXT_KEYS,'plan contains nonallowlisted fields')
        M.ensure(p['case'] in C.CASES and type(p['step']) is int and 0<=p['step']<C.ELIGIBLE_PREFIX and type(p['ahu']) is int and p['ahu']>=0
                 and type(p['candidate']) is int and p['candidate']>=0 and p['candidate']!=p['incumbent'],'invalid candidate/day scope')
        M.ensure(all(digest_hex(p[k]) for k in ('menu_sha256','decision_state_sha256','expected_score_digest','native_action_sha256'))
                 and len(p['prefix_obs_sha256'])==p['step']+1 and len(p['prefix_action_sha256'])==p['step']
                 and all(map(digest_hex,p['prefix_obs_sha256']+p['prefix_action_sha256'])),'prefix digests incomplete')
        b=np.asarray(p['bias'],float);v=np.asarray(p['resource_delta'],float);a=np.asarray(p['anchor_continuous_action'],np.float32);d=np.asarray(p['anchor_discrete_action'],np.int32)
        M.ensure(b.shape==(5,) and np.all(abs(b)==1.) and v.shape==(5,) and np.isfinite(v).all() and np.all(abs(v)<=2.)
                 and a.ndim==1 and d.ndim==1 and np.isfinite(a).all() and np.all(abs(a)<=1.) and np.all((d==0)|(d==1)),'illegal predeclared candidate command/witness')
        M.ensure(E.actual_command_hash({'continuous_action':a,'discrete_action':d})==p['native_action_sha256'],'native reference command mismatch')
        tag=plan_tag(p);M.ensure(tag not in tags,'duplicate frozen candidate');tags.add(tag)
        key=(p['step'],p['ahu'],p['public_day']);states.setdefault(p['case'],{}).setdefault(key,[]).append(p['candidate'])
    for c,slots in states.items():
        M.ensure(len(slots)<=C.MAX_STATES and len({k[2] for k in slots})==len(slots) and all(0<len(v)<=C.MAX_CHOICES and len(v)==len(set(v)) for v in slots.values()),'too many/duplicate states/challengers')
    return plans

def anchor_guard_support(anchor,ev,plan):
    r=anchor['v71_storage_guard_report'];st=plan['step']
    M.ensure(anchor['storage_verified_emitted_command_ticks']==STEPS and anchor['steps']==STEPS and not r['fault_latched'] and not r['outstanding_unverified']
             and int(r['unverified_steps'])==0 and int(r['clock_discontinuities'])==0 and int(r['invalid_observation_steps'])==0
             and int(r['invalid_tank_steps'])==0 and int(r['invalid_room_steps'])==0,'anchor lacks all-tick actual storage record validity')
    tick=int(r['abs_tick'])-(STEPS-1)+st
    prior=[q for q in r['events'] if int(q[0])<=tick]
    # Source V71.prepare explicitly sets actual=reference=measured when
    # preceding transaction unmodified; source finish sets native=issued
    # on unmodified action. All 1152 snapshots were recorded. No modified
    # transaction event before this state. Anchor does not retain per-tick
    # previous object, so this is a source+complete-receipt proof, not a
    # fabricated direct historical storage snapshot.
    M.ensure(not prior and float(ev['context']['actual_tank_K'])==float(plan['context']['actual_tank_K']),'anchor retained/modified storage context unsupported')
    return {'event_step':st,'event_abs_tick':tick,'all_actual_storage_records':anchor['storage_verified_emitted_command_ticks'],
            'clock_invalid_fault_counts_zero':True,'previous_or_current_modified_event_count':len(prior),
            'anchor_context_raw_measured_tank_K':float(ev['context']['actual_tank_K']),
            'anchor_context_raw_equals_actor_native_context':True,'first_modified_event_tick':min((int(q[0]) for q in r['events']),default=None),
            'scope':'source-supported anchor pre-intervention tie reconstruction: exact native prepare/finish, all-tick actual records, no prior/current modified transaction event. Not a direct historical per-tick previous snapshot.'}

def scenario_cap(view,case):
    p=next(x for x in M.read(view)['plans'] if x['id']==case and x['split']=='train')
    cfg=Path(p['config_path']);M.ensure(M.sha(cfg)==p['config_sha256'],'exact generated config changed')
    text=cfg.read_text()
    cap=re.findall(r'^max_recirculation\s*=\s*([0-9.]+)\s*$',text,re.M)
    refs=re.findall(r'^\s*max_recirculation\s*=\s*%max_recirculation\s*$',text,re.M)
    M.ensure(len(cap)==1 and len(refs)==int(p['num_ahus']),'physical recirculation cap binding unverified')
    x=float(cap[0]);M.ensure(0<=x<=1,'invalid actual simulator recirculation cap')
    return {'config_sha256':p['config_sha256'],'recirculation_cap_fraction':x,'bound_ahu_count':len(refs),'room_count':int(p['num_rooms'])}

def storage_tie(policy,obs,action,plan):
    b=policy.baseline;a=policy.actor;s=policy.storage_safety;p=getattr(s,'previous',None)
    M.ensure(isinstance(p,dict) and {'actual','reference','native','issued','gap','modified'}<=set(p) and s.valid and not s.fault_latched and not s.outstanding_unverified,
             'FORK_ABORT: missing/invalid actual selected storage transaction record')
    raw=float(b._value(obs,b.fields['hws_supply_water_temperature_sensor']))
    w=int(b.water_supply);issued=norm_native(action['continuous_action'][w],310.,350.)
    anchor=norm_native(plan['anchor_continuous_action'][w],310.,350.)
    M.ensure(np.isfinite([raw,*[float(p[k]) for k in ('actual','reference','native','issued','gap')],issued,anchor]).all()
             and not p['modified'] and p['gap']==0. and p['actual']==p['reference']==raw==float(a.ctx_tank)==float(plan['context']['actual_tank_K'])
             and p['native']==p['issued']==issued==anchor,
             'FORK_ABORT: actual/reference/raw/native/issued storage tie did not hold before env.step')
    return {'step':int(plan['step']),'actual':float(p['actual']),'reference':float(p['reference']),'native':float(p['native']),'issued':float(p['issued']),
            'gap':float(p['gap']),'modified':bool(p['modified']),'raw_measured_tank_K':raw,'selected_actor_ctx_tank_K':float(a.ctx_tank),
            'anchor_emitted_native_water_target_K':anchor,'actual_final_emitted_water_target_K':issued,'exact_storage_tie':True}

def room_map(policy,meta,scenario):
    b=policy.baseline;rev={i:k for k,i in b.fields.items()}
    norm=meta['action_normalization_metadata'];assign=meta['ahu_zone_assignments']
    out=[];seen=set()
    for j,u in enumerate(b.ahus):
        names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1) for z in u['zones']]
        M.ensure(len(names)==len(set(names)) and not seen.intersection(names),'ambiguous actual room assignment')
        seen.update(names);match=[str(k) for k,v in assign.items() if set(v)==set(names)]
        M.ensure(len(match)==1,'cannot identify actual public AHU room mapping')
        key=match[0]+'_recirculation_percentage_command';n=norm[key]
        M.ensure(tuple(float(n[k]) for k in ('min_native_value','max_native_value','min_normalized_value','max_normalized_value'))==(0.,1.,-1.,1.),'unexpected actual recirculation command normalization')
        out.append({'ahu_ordinal':j,'ahu_id':match[0],'room_names':names,'recirc_index':int(u['recirc']),'run_index':int(u['run']),
                    'recirc_cap':float(scenario['recirculation_cap_fraction'])})
    M.ensure(len(out)==scenario['bound_ahu_count'] and len(seen)==scenario['room_count'],'incomplete actual room/AHU mapping')
    return out

def passive_actual_air_state(env,groups,action):
    # Diagnostic label only, after official env.step/reward acquisition.
    # No extra occupancy/reward call or action modification. Device property
    # reads confirm that source-supported normalized/clipped recirc/run
    # mapping truly matches the simulated devices.
    hvac=env.building.simulator._hvac;objects={str(a.device_id()):a for a in hvac.air_handler.ahu_zones_map}
    M.ensure(set(objects)=={g['ahu_id'] for g in groups},'actual AHU mapping differs from public metadata')
    out=[]
    for g in groups:
        a=objects[g['ahu_id']];cap=float(a._max_recirculation)
        rec=float(a.recirculation);run=int(a.run_command)
        exp=min(max(norm_native(action['continuous_action'][g['recirc_index']]),0.),cap)
        M.ensure(cap==g['recirc_cap'] and rec==exp and run==int(action['discrete_action'][g['run_index']]),'actual device applied recirculation/run mismatch')
        for room in g['room_names']:
            vs=hvac.get_vav_ids_for_zone(room)
            M.ensure(bool(vs) and all(str(hvac.vavs[vid].air_handler.device_id())==g['ahu_id'] for vid in vs),'physical VAV room-AHU assignment ambiguous')
        out.append({**g,'applied_recirculation':rec,'actual_run_status':run,'expected_clipped_recirculation':exp,'device_metadata_validated':True})
    return out

def delivered_outdoor_air(anchor_flow,fork_flow,rooms,groups,anchor_action,fork_action,step):
    x=np.asarray(anchor_flow,dtype=float);y=np.asarray(fork_flow,dtype=float);rooms=list(map(str,rooms))
    M.ensure(x.shape==y.shape==(len(rooms),) and len(set(rooms))==len(rooms) and np.isfinite(x).all() and np.isfinite(y).all() and np.all(x>=0) and np.all(y>=0),'reported capped zone airflow invalid')
    rows={};mapping={room:g for g in groups for room in g['room_names']}
    M.ensure(set(mapping)==set(rooms) and sum(len(g['room_names']) for g in groups)==len(rooms),'incomplete or overlapping report-room and actual VAV/AHU mapping')
    for i,room in enumerate(rooms):
        g=mapping[room];k=g['recirc_index'];j=g['run_index'];cap=g['recirc_cap']
        # Official reward actual flow includes proportional AHU cap. Applied
        # recirc known via pinned action normalizer, setter and generated
        # actual cap. Off device provides zero outdoor flow irrespective of
        # the small VAV minimum flow in the source.
        ar=min(max(norm_native(anchor_action['continuous_action'][k]),0.),cap)
        fr=min(max(norm_native(fork_action['continuous_action'][k]),0.),cap)
        arun=int(anchor_action['discrete_action'][j]);frun=int(fork_action['discrete_action'][j])
        M.ensure(g['device_metadata_validated'] and fr==g['applied_recirculation']==g['expected_clipped_recirculation'] and frun==g['actual_run_status'] and arun==frun,'applied recirc/run or source-backed anchor model unsupported')
        ax=float(x[i])*(1.-ar)*arun;fy=float(y[i])*(1.-fr)*frun
        rows[room]={'ahu_ordinal':g['ahu_ordinal'],'anchor_total_reported_m3s':float(x[i]),'fork_total_reported_m3s':float(y[i]),
                    'anchor_applied_recirculation_source_reconstructed':ar,'fork_applied_recirculation_observed':fr,'fan_running':bool(frun),
                    'anchor_model_delivered_OA_m3s':ax,'fork_model_delivered_OA_m3s':fy,'delta_m3s':fy-ax,'nondecrease':fy>=ax}
    return {'step':step,'verified':True,'all_room_model_delivered_OA_nondecrease':all(z['nondecrease'] for z in rows.values()),
            'room_count':len(rows),'rooms':rows,'scope':'modeled actual delivered outdoor airflow in pinned simulator: official capped room reward flow × complement of normalized/clipped AHU recirculation, zero when AHU off. Fork physical recirc/run and topology passively observed post-step. Anchor recirc reconstructed from exact action/config/setter, not directly logged physical sensor. No field ventilation/IAQ claim.'}

class ReviewedCollector(C.Collector):
    def __init__(self,*args,scenario_cap_config,**kwargs):
        self._review_cap=scenario_cap_config;self._review_policy=None
        super().__init__(*args,**kwargs)
        base_load=self.load_env
        def wrapped_load(config):
            env=base_load(config);base_step=env.step;counter=0
            def wrapped_step(action):
                nonlocal counter
                out=base_step(action)
                if counter==self.plan['step']:
                    g=self._review_policy.v73_diagnostics
                    try:
                        groups=g['reviewed_room_map'];g['reviewed_actual_air_state']=passive_actual_air_state(env,groups,action)
                    except (AttributeError,KeyError,ValueError,TypeError,IndexError,ArithmeticError) as err:
                        # Keep recorded actual outcome but mark unavailable;
                        # no learned label can qualify as OA safe.
                        g['reviewed_actual_air_state_error']=type(err).__name__+': '+str(err)
                counter+=1;return out
            env.step=wrapped_step
            return env
        self.load_env=wrapped_load
    def _policy(self,variant,theta,meta,spec):
        p=super()._policy(variant,theta,meta,spec);self._review_policy=p
        base_get=p.get_action
        g=p.v73_diagnostics
        try:g['reviewed_room_map']=room_map(p,meta,self._review_cap)
        except (AttributeError,KeyError,ValueError,TypeError,IndexError,ArithmeticError) as err:g['reviewed_room_map_error']=type(err).__name__+': '+str(err)
        def reviewed_get(obs):
            step=len(g['observation_sha256']);a=base_get(obs)
            if step==self.plan['step']:
                g['reviewed_actual_storage_tie']=storage_tie(p,obs,a,self.plan)
                # Unsupported physical metadata mapping fails before an
                # intervention, not after silently claiming service preserved.
                M.ensure('reviewed_room_map' in g,'FORK_ABORT: actual delivered-airflow mapping unsupported before env.step')
            return a
        p.get_action=reviewed_get
        return p

def job(payload):
    args,case,plan,cap,out=payload
    z=model.load_checkpoint(args['zero'],parent_sha256=E.V71_SHA)
    ev=ReviewedCollector(args['repo'],args['view'],args['parent'],args['template'],
        lock_path=args['lock'],approved_lock_sha=args['lock_sha'],root_approved=True,mode='fork',plan=plan,scenario_cap_config=cap)
    r=ev.evaluate(z,case,STEPS,variant='v73',requested_phase='train',out=out,trace=True)
    M.ensure(r['scenario']==case and r['split']=='train' and r['steps']==STEPS and r['run_lock_sha256']==args['lock_sha'] and r['source_sha256']==C.TEMPLATE and r['theta_sha256']==model.theta_digest(z),'wrong reviewed actual receipt')
    g=C.diag(r);M.ensure(g['mode']=='fork' and g['actual_action_sha256']==r['action_step_sha256'] and len(g['observation_sha256'])==STEPS and g['reviewed_actual_storage_tie']['exact_storage_tie'],'wrong reviewed actual intervention receipt')
    return r

def reviewed_qualification(anchor,fork,plan,anchor_dir,fork_dir):
    base=C.qualify(anchor,fork,plan,anchor_dir,fork_dir);g=C.diag(fork)
    M.ensure(g['reviewed_actual_storage_tie']['exact_storage_tie'] and g['reviewed_actual_storage_tie']['step']==plan['step'],'actual storage tie receipt missing')
    try:
        air=g['reviewed_actual_air_state'];st=plan['step']
        with np.load(Path(anchor_dir)/'trace.npz',allow_pickle=False) as x,np.load(Path(fork_dir)/'trace.npz',allow_pickle=False) as y:
            names=x['room_names'];M.ensure(np.array_equal(names,y['room_names']),'actual trace room identity changed')
            oa=delivered_outdoor_air(x['reported_airflow_m3s'][st],y['reported_airflow_m3s'][st],names,air,
                {'continuous_action':x['final_continuous_action'][st],'discrete_action':x['final_discrete_action'][st]},
                {'continuous_action':y['final_continuous_action'][st],'discrete_action':y['final_discrete_action'][st]},st)
    except (KeyError,ValueError,AttributeError,TypeError,IndexError,ArithmeticError) as err:
        oa={'verified':False,'all_room_model_delivered_OA_nondecrease':False,'scope':'delivered outdoor air unverified: cannot qualify','error':type(err).__name__+': '+str(err),'passive_error':g.get('reviewed_actual_air_state_error')}
    base['prior_gate_without_added_actual_OA']=base['qualified_meaningful_joint']
    base['reviewed_actual_storage_tie']=g['reviewed_actual_storage_tie']
    base['modeled_delivered_outdoor_air']=oa
    base['qualified_meaningful_joint']=bool(base['qualified_meaningful_joint'] and oa['verified'] and oa['all_room_model_delivered_OA_nondecrease'])
    return base

def execute(args,tasks,workers,progress):
    M.ensure(1<=workers<=MAX_WORKERS,'reviewed fork worker cap')
    pending={};it=iter(tasks);res={};reason=None;minimum=10**30
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        while True:
            while not reason and len(pending)<workers:
                a=C.available();minimum=min(a,minimum)
                if a<2*1024**3:reason='memory guard stopped new launches';break
                t=next(it,None)
                if t is None:break
                case,plan,cap,path=t;pending[pool.submit(job,(args,case,plan,cap,str(path)))]=t
            if not pending:break
            done,_=cf.wait(pending,timeout=10.,return_when=cf.FIRST_COMPLETED)
            avail=C.available();minimum=min(minimum,avail)
            if avail<2*1024**3:reason=reason or 'memory guard stopped new launches, active lanes drain'
            for f in done:
                t=pending.pop(f)
                try:r=f.result();res[str(t[3])]=r
                except Exception as e:
                    reason='exact prefix/selected state/command/guard/actual receipt mismatch; stop new launches and no retry'
                    M.write(progress.with_name('error.json'),{'scope':'reviewed FIT-only fork aborted','type':type(e).__name__,'message':str(e),'completed':len(res)})
                    continue
                q=r['v71_storage_guard_report']
                if q['fault_latched'] or q['outstanding_unverified'] or int(q['unverified_steps'])>0:reason='actual storage fault/unverified, stop new launches'
                print({'case':t[0],'step':t[1]['step'],'candidate':t[1]['candidate'],'completed':len(res),'actual_steps':r['steps']},flush=True)
            M.write(progress,{'requested':len(tasks),'complete':len(res),'reason':reason,'minimum_available_mem_bytes':minimum})
    M.ensure(not reason and len(res)==len(tasks),reason or 'incomplete reviewed fixed sample')
    return res

def review_metadata(repo,view,base_lock,protocol,anchor,out):
    M.ensure(M.sha(base_lock)==ANCHOR_LOCK and M.sha(protocol)==ANCHOR_PROTOCOL and M.sha(anchor/'fork-plan.json')==PLAN_SHA and M.sha(anchor/'anchor-parity.json')==PARITY_SHA,'frozen native anchors/plan mismatch')
    C.load_protocol(base_lock,protocol,ANCHOR_LOCK,ANCHOR_PROTOCOL)
    R=M.read(anchor/'fork-plan.json');plans=validate_plans(R);root=anchor/'anchors'
    M.ensure(R['plans']==C.select_plans(root) and R['native_anchor_sha256']=={c:M.sha(root/c/'receipt.json') for c in C.CASES}
             and R['causal_menu_sha256']=={c:M.sha(root/c/'causal-menu.json') for c in C.CASES},'frozen causal-only sampling does not exactly reproduce')
    caps={c:scenario_cap(view,c) for c in C.CASES};guard={}
    for p in plans:
        b=C.load_receipt(root/p['case'])
        event=next(e for e in C.diag(b)['events'] if e['step']==p['step'] and e['ahu']==p['ahu'])
        guard[plan_tag(p)]=anchor_guard_support(b,event,p)
    o={'scope':'separately reviewed immutable contextual fork stage, FIT only; metadata prep no launch approval',
       'anchor_lock_sha256':ANCHOR_LOCK,'anchor_protocol_sha256':ANCHOR_PROTOCOL,'anchor_parity_sha256':PARITY_SHA,'exact_no_resample_fork_plan_sha256':PLAN_SHA,
       'template_sha256':C.TEMPLATE,'source_sha256':review_source_pins(),'public_simulator_source_sha256':source_proof(repo),
       'case_caps':caps,'anchor_source_supported_storage_tie':guard,'plan_tags':[plan_tag(p) for p in plans],
       'max_future_forks':MAX_FORKS,'max_future_ticks':MAX_FORKS*STEPS,'max_total_new_ticks_including_anchors':(MAX_FORKS+len(C.CASES))*STEPS,'max_workers':MAX_WORKERS,'memory_min_available_bytes':2*1024**3,
       'pre_step_added_guard':'non-None valid actual V71 previous, actual=reference=raw=actor ctx=anchor measured; gap zero, modified false, native=issued=decoded actual and anchor water target; actual all other AHU/plant invariants original wrapper; exact mapping normalizers known or abort before env.step',
       'post_step_added_OA':'exact actual capped reward room flow × complement of normalized clipped recirc × actual same fan run status. Fork actual device recirc/run/topology passively observed after step; baseline reconstructed from exact emitted command and source/config max. All rooms nondecrease zero tolerance; if unsupported mark OA unverified/no qualification.',
       'qualification':'unchanged original actual material continuation gain≥0.1%, lower weighted E/C, D and raw nonincrease, all strict room/opening×room/tail nonworse, next complete actual opening and no guard faults; additionally exact actual storage tie and verified OA nondecrease. No fitting unless ≥4 qualifying across ≥2 geometry IDs and climate groups, no CAL/final.'
    }
    M.write(out,o);return o

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for m in ('register','forks'):
        q=sub.add_parser(m)
        for k in ('repo','view','parent','template','zero','lock','protocol','anchor','review_lock'):q.add_argument('--'+k.replace('_','-'),type=Path,required=True)
        if m=='forks':
            q.add_argument('--out',required=True,type=Path);q.add_argument('--workers',type=int,default=2);q.add_argument('--approved-review-sha',required=True);q.add_argument('--root-approved-run',action='store_true')
    a=p.parse_args()
    M.ensure(M.sha(a.view)==E.ROLE_PINS['train'][0] and M.sha(a.parent)==E.V71_SHA and M.sha(a.template)==C.TEMPLATE and M.sha(a.zero)==M.read(a.protocol)['zero_checkpoint_sha256'],'exact baseline source/view/zero differs')
    if a.cmd=='register':
        M.ensure(not a.review_lock.exists(),'review metadata already exists');review_metadata(a.repo,a.view,a.lock,a.protocol,a.anchor,a.review_lock);print(M.sha(a.review_lock));return
    M.ensure(a.root_approved_run and M.sha(a.review_lock)==a.approved_review_sha and 1<=a.workers<=MAX_WORKERS,'no exact guardian launch approval')
    V=M.read(a.review_lock);M.ensure(V['source_sha256']==review_source_pins() and V['public_simulator_source_sha256']==source_proof(a.repo) and V['exact_no_resample_fork_plan_sha256']==M.sha(a.anchor/'fork-plan.json')==PLAN_SHA and V['anchor_lock_sha256']==M.sha(a.lock)==ANCHOR_LOCK and V['anchor_protocol_sha256']==M.sha(a.protocol)==ANCHOR_PROTOCOL,'changed reviewed source/lock/plan')
    R=M.read(a.anchor/'fork-plan.json');plans=validate_plans(R);root=a.anchor/'anchors';M.ensure(R['native_anchor_sha256']=={c:M.sha(root/c/'receipt.json') for c in C.CASES} and R['causal_menu_sha256']=={c:M.sha(root/c/'causal-menu.json') for c in C.CASES},'changed anchor receipts/menus')
    M.ensure(V['case_caps']=={c:scenario_cap(a.view,c) for c in C.CASES},'changed physical simulator cap')
    args={k:str(getattr(a,k).resolve()) for k in ('repo','view','parent','template','zero','lock')};args['lock_sha']=ANCHOR_LOCK
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    paths=[out/plan_tag(x) for x in plans];M.write(out/'run_freeze.json',{'review_lock_sha256':a.approved_review_sha,'plan_sha256':PLAN_SHA,'tags':list(map(plan_tag,plans)),'workers':a.workers,'max_actual_ticks':MAX_FORKS*STEPS})
    execute(args,[(x['case'],x,V['case_caps'][x['case']],path) for x,path in zip(plans,paths)],a.workers,out/'progress.json')
    rows=[reviewed_qualification(C.load_receipt(root/x['case']),C.load_receipt(path),x,root/x['case'],path) for x,path in zip(plans,paths)]
    good=[x for x in rows if x['qualified_meaningful_joint']]
    climates={C.load_receipt(root/x['case'])['climate_group'] for x in good};layouts={C.load_receipt(root/x['case'])['building_group'] for x in good}
    sufficient=bool(len(good)>=4 and len(climates)>=2 and len(layouts)>=2)
    result={'scope':'reviewed actual FIT-only one-decision contextual contrasts; no fit or promotion, native anchors unchanged','review_lock_sha256':a.approved_review_sha,'actual_anchors':4,'actual_forks':len(rows),'total_actual_ticks':(len(rows)+4)*STEPS,'qualified':len(good),'qualified_layout_count':len(layouts),'qualified_climate_count':len(climates),'enough_support_for_separate_fit_review':sufficient,'rows':rows}
    M.write(out/'result.json',result);print('qualified',len(good),'enough fit support?',sufficient,'SHA',M.sha(out/'result.json'))
if __name__=='__main__':main()
