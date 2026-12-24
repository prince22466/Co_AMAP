"""Research-only one-decision contextual resource fork logger.

Append after the exact ORIGINAL V73 zero template. All learned heads remain
zero. Outside an explicitly attached FIT exploration plan, action is exact
native V71. No private labels, reward, future occupancy or weather accessed.
"""
from itertools import product as _ctx_product
import hashlib as _ctx_hashlib

def _ctx_digest(*arrays):
    q=_ctx_hashlib.sha256()
    for a in arrays:
        b=np.ascontiguousarray(a)
        if b.dtype.kind not in 'biuf':raise ValueError('unsupported nonnumeric decision-state digest')
        q.update(str(b.shape).encode()+b'\0'+b.dtype.str.encode()+b'\0'+b.tobytes())
    return q.hexdigest()

def _ctx_action_digest(action):
    a=np.asarray(action['continuous_action'],dtype='<f4');d=np.asarray(action['discrete_action'],dtype='<i4')
    return _ctx_hashlib.sha256(a.tobytes()+d.tobytes()).hexdigest()

def _ctx_hex_f32(v):return np.asarray(v,dtype='<f4').tobytes().hex()

def _ctx_native_airside(actor,ahu_idx,sat,recirc,peak,air):
    unit=actor.baseline.ahus[ahu_idx]
    z=_v73_decode_running(actor,float(sat),float(recirc),float(peak),air)
    if z is None:return None
    pc,sc,rc,dc=z[4]
    indices=[unit['pressure'],unit['supply'],unit['recirc'],*[x['damper'] for x in unit['zones']]]
    vals=[pc,sc,rc,*[dc[i:i+4] for i in range(0,len(dc),4)]]
    return {str(k):v.hex() for k,v in zip(indices,vals)}

def _ctx_match_airside(action,expected):
    return expected is not None and all(_ctx_hex_f32(action['continuous_action'][int(k)])==v for k,v in expected.items())

def _ctx_native_vertex_challengers(native,features,mask,inc,gain_floor):
    """Enumerate actually selectable finite native alternatives, not direct action forcing.

    This is fixed offline exploration support from the exact published V73
    bounded preference transform and normal native gain floor. A vertex is
    just an exploration witness, not a deployed policy or learned value.
    """
    cost=np.asarray(native,dtype=float);F=np.asarray(features,dtype=float);ok=np.asarray(mask,dtype=bool)
    legal=ok&np.isfinite(cost)
    if not legal[inc] or legal.sum()<=1:return {}
    spread=float(cost[legal].max()-cost[legal].min())
    if not math.isfinite(spread) or spread<=0:return {}
    found={}
    for vertex in _ctx_product((-1.,1.),repeat=len(RESOURCE_FEATURES)):
        bias=np.asarray(vertex,dtype=float)
        j=choose_resource_candidate(cost,F,bias,ok,inc)
        if j==inc or j in found:continue
        adj=float(np.clip((F[j]-F[inc])@bias/len(RESOURCE_FEATURES),-1.,1.))*spread
        candidate=cost.copy();candidate[j]=cost[j]+adj
        if _v73_native_index(candidate,gain_floor)!=j:continue
        found[j]=(bias,candidate)
    return found

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _rollout_score(self,run0,sat0,recirc0,peak0,air0,valve0,outside,weights_area,current,idle,gain,mem,
                       real_low,real_high,inner_low,inner_high,safe_margin,vacant,
                       w_elec,w_gas,occ,term_elec,term_gas,term_scale,sl,forecast_risk):
        args=(run0,sat0,recirc0,peak0,air0,valve0,outside,weights_area,current,idle,gain,mem,real_low,real_high,
              inner_low,inner_high,safe_margin,vacant,w_elec,w_gas,occ,term_elec,term_gas,term_scale,sl,forecast_risk)
        native=super()._rollout_score(*args)
        if not getattr(self,'_ctx_probe_active',False):return native
        if (self._v73_active or not self.ctx_now or self.ctx_empty or self.ctx_eod_off or self.holiday_mode or forecast_risk
                or self._cur_ahu_idx is None or self._v73_raw_tank is None or self._v73_raw_tank!=self.ctx_tank
                or self.hvac_id is None or not math.isfinite(self.ctx_hod) or not math.isfinite(self.ctx_people) or self.ctx_people<0. or not np.isfinite(native).any() or np.isnan(native).any() or np.isneginf(native).any()):
            return native
        ahu=int(self._cur_ahu_idx);plan=getattr(self,'_ctx_probe_plan',None);step=int(self._ctx_probe_step)
        # Logger only first two distinct eligible public days in first 48h.
        if plan is not None and (step!=plan['step'] or ahu!=plan['ahu']):return native
        if plan is None and not getattr(self,'_ctx_probe_log_window',False):return native
        try:
            inc=_v73_native_index(native,self.min_gain_frac)
            if not np.isfinite(native[inc]) or not run0[inc]:return native
            cap=float(self.hvac_id.get_ahu_max_flow(ahu))*self.AIR_RHO_CP
            sig=np.asarray(self.response.sigma[sl],dtype=float)
            F=_v73_resource_features(self,sat0,recirc0,peak0,air0,valve0,cap)
            mask=np.zeros(len(native),dtype=bool);mask[inc]=True
            for j in np.flatnonzero(np.isfinite(native)):
                if j!=inc:mask[j]=_v73_same_step_safe(self,run0,sat0,recirc0,peak0,air0,valve0,current,idle,gain,
                    weights_area,outside,real_low,real_high,inc,int(j),cap,sig)
            found=_ctx_native_vertex_challengers(native,F,mask,inc,self.min_gain_frac)
            if not found:return native
            incumbent_airside=_ctx_native_airside(self,ahu,sat0[inc],recirc0[inc],peak0[inc],air0[inc])
            if incumbent_airside is None:return native
            # Reproduce exact menu, costs and all causal state actually used
            # in MPC scoring, even if some cost entries are +inf.
            menu_digest=_ctx_digest(run0,sat0,recirc0,peak0,air0,valve0,native,F,mask)
            state_digest=_ctx_digest(current,idle,gain,mem,sig,weights_area,inner_low,inner_high,safe_margin,vacant,
                np.asarray([outside,real_low,real_high,float(self._v73_raw_tank),cap,self.ctx_hod,self.ctx_people],dtype='<f8'),
                w_elec,w_gas,occ,term_elec,term_gas,term_scale)
            choices=[];scores={}
            for j,(bias,result) in sorted(found.items()):
                ex=_ctx_native_airside(self,ahu,sat0[j],recirc0[j],peak0[j],air0[j])
                if ex is None:continue
                choices.append({'candidate':int(j),'bias':bias.tolist(),'airside_expected':ex,
                    'resource_delta':(F[j]-F[inc]).tolist(),'native_cost_delta':float(native[j]-native[inc]),
                    'requested_valves':np.asarray(valve0[j],dtype=float).tolist(),
                    'expected_score_digest':_ctx_digest(result)})
                scores[int(j)]=result
            if not choices:return native
            event={'step':step,'ahu':ahu,'incumbent':int(inc),'menu_sha256':menu_digest,'decision_state_sha256':state_digest,
                    'incumbent_airside_expected':incumbent_airside,'choices':choices,
                    # Variable room rows in native AHU order, no identity in
                    # the learning feature contract. Everything public causal.
                    'context':{'current_K':np.asarray(current).tolist(),'idle_K':np.asarray(idle).tolist(),
                     'gain':np.asarray(gain).tolist(),'memory':np.asarray(mem).tolist(),'sigma_K':sig.tolist(),
                     'native_inferred_vacant':np.asarray(vacant,dtype=bool).tolist(),
                     'real_low_K':float(real_low),'real_high_K':float(real_high),'outside_K':float(outside),
                     'actual_tank_K':float(self._v73_raw_tank),'flow_cap':cap,'public_headcount':float(self.ctx_people),
                     'hour':float(self.ctx_hod),'incumbent_resource_features':F[inc].tolist(),
                     'native_cost':float(native[inc]),'native_safe_margin_K':np.asarray(safe_margin).tolist()}}
            if plan is None:
                self._ctx_pending_events.append(event)
                return native
            # Plan is training-only frozen before fork, exact candidate/menu
            # state/score digest must match the native anchor at this tick.
            if (plan['menu_sha256']!=menu_digest or plan['decision_state_sha256']!=state_digest
                    or plan['incumbent']!=inc):return native
            target=int(plan['candidate']);choice=next((x for x in choices if x['candidate']==target),None)
            if choice is None or choice['bias']!=plan['bias'] or choice['expected_score_digest']!=plan['expected_score_digest']:return native
            self._ctx_pending_selected=choice
            return scores[target]
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
            return native  # wrapper verifies counterfactual was selected or aborts before env.step

class TransferPolicy(TransferPolicy):
    """Attached plan read only; guard validates exact actual fork prefix/actions."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.contextual_fork_plan=None
        self.v73_diagnostics={'mode':'off','observation_sha256':[],'actual_action_sha256':[],
                             'events':[],'event_days':[],'actual_intervention':None}
    def configure_contextual_fork(self,mode,plan=None):
        if mode not in ('anchor','fork') or (mode=='fork')!=(plan is not None) or self.v73_diagnostics['observation_sha256']:raise ValueError('bad research fork configuration')
        if self.actor._v73_active:raise ValueError('research logger requires zero residual heads')
        self.contextual_fork_plan=plan
        self.v73_diagnostics['mode']=mode
    def get_action(self,obs):
        g=self.v73_diagnostics;mode=g['mode']
        if mode=='off':return super().get_action(obs)
        a=self.actor;b=self.baseline;step=len(g['observation_sha256']);plan=self.contextual_fork_plan
        oh=_ctx_digest(np.asarray(obs))
        if plan is not None and step<=plan['step'] and oh!=plan['prefix_obs_sha256'][step]:raise ValueError('FORK_ABORT: public causal observation/prefix mismatch before action')
        g['observation_sha256'].append(oh)
        tick=_v73_tick(a,b,obs);day=None if tick is None else int(tick)//288
        sf=self.storage_safety
        supported=(not sf.fault_latched and not sf.outstanding_unverified and tick is not None)
        a._v73_raw_tank=_v73_reception(a,b,obs)
        a._ctx_probe_step=step;a._ctx_probe_plan=plan
        a._ctx_probe_active=bool(supported and (mode=='anchor' or step==plan['step']))
        a._ctx_probe_log_window=bool(step<576 and day not in g['event_days'] and len(g['events'])<2)
        a._ctx_pending_events=[];a._ctx_pending_selected=None
        result=super().get_action(obs)
        a=self.actor # selected after V71 measured-tank rollback transaction
        ah=_ctx_action_digest(result);g['actual_action_sha256'].append(ah)
        if plan is not None and step<plan['step'] and ah!=plan['prefix_action_sha256'][step]:raise ValueError('FORK_ABORT: exact native command history mismatch before env.step')
        previous=getattr(self.storage_safety,'previous',None)
        external_ok=(not self.storage_safety.fault_latched and not self.storage_safety.outstanding_unverified and
                    (previous is None or (not previous['modified'] and previous['gap']==0.)))
        if mode=='anchor' and a._ctx_probe_log_window and external_ok:
            for ev in sorted(a._ctx_pending_events,key=lambda x:x['ahu']):
                if not _ctx_match_airside(result,ev['incumbent_airside_expected']):continue
                ev['public_day']=day;ev['public_obs_sha256']=oh;ev['native_action_sha256']=ah
                g['events'].append(ev);g['event_days'].append(day);break
        if plan is not None and step==plan['step']:
            expected=a._ctx_pending_selected
            if expected is None or not external_ok or not _ctx_match_airside(result,expected['airside_expected']):
                raise ValueError('FORK_ABORT: actual selected resource challenger/guard did not match frozen menu')
            native=np.asarray(plan['anchor_continuous_action'],dtype=np.float32);nd=np.asarray(plan['anchor_discrete_action'],dtype=np.int32)
            x=np.asarray(result['continuous_action'],dtype=np.float32);d=np.asarray(result['discrete_action'],dtype=np.int32)
            unit=b.ahus[int(plan['ahu'])]
            allowed={unit['pressure'],unit['supply'],unit['recirc'],*[u['damper'] for u in unit['zones']],*[u['valve'] for u in unit['zones']]}
            valves=np.asarray([u['valve'] for u in unit['zones']],dtype=np.int64)
            other=np.asarray([k for k in range(len(x)) if k not in allowed],dtype=np.int64)
            # Exact building common water/pump/tank and other AHUs unchanged
            # at intervention; actual normalized valve requests cannot grow.
            if (not np.array_equal(d,nd) or not np.array_equal(x[other].view(np.uint32),native[other].view(np.uint32))
                    or np.any(x[valves]>native[valves]) or float(np.max(x[valves]))!=float(np.max(native[valves]))):
                raise ValueError('FORK_ABORT: global plant/other AHU/actual packed shared-water invariant failed')
            g['actual_intervention']={'step':step,'ahu':plan['ahu'],'candidate':plan['candidate'],
                'menu_sha256':plan['menu_sha256'],'decision_state_sha256':plan['decision_state_sha256'],
                'native_action_sha256':plan['native_action_sha256'],'actual_action_sha256':ah,
                'different':bool(ah!=plan['native_action_sha256']),'actual_unchanged_shared_plant_other_AHUs':True,
                'actual_valve_nonincrease_and_same_local_max':True}
        return result
