"""Forecast-conditioned V73 soft readiness on exact V72; no oracle or RL residual."""
V73_PLANNER_ENABLED=True
V73_PLANNER_MODE='soft_existing_service'
V73_HARD_ARRIVAL_THRESHOLD=None

def _v73_complete_zone_map(b):
    """Authenticate the static organizer room -> sensor -> actuator map once per episode.

    The native parser can skip a missing zone or accept repeated identifiers.
    Its permissive fallback stays untouched; only the optional planner abstains.
    """
    try:
        meta=b.building_meta_data
        assignments=meta['ahu_zone_assignments']
        fields=list(meta['observation_field_names'])
        controls=meta['zone_action_indices']
        if not assignments or len(assignments)!=len(b.ahus):return False
        # The base policy uses numeric AHU order. Verify the parsed physical
        # rows, not just the number of learned-row features.
        def order(key):
            m=re.search(r"\d+",str(key))
            return (int(m.group()) if m else -1,str(key))
        rooms=set();sensors=set();actions=set()
        plant=set(b.supply_indices+b.pressure_indices+b.recirc_indices+b.water_indices)
        for key,unit in zip(sorted(assignments,key=order),b.ahus):
            declared=assignments[key]
            if not declared or len(declared)!=len(unit['zones']):return False
            for room,zone in zip(declared,unit['zones']):
                vav=str(room).replace('room_','VAV_')
                name=vav+'_zone_air_temperature_sensor'
                idx=zone['temperature']
                if (vav in rooms or fields.count(name)!=1 or idx in sensors or
                        not 0<=idx<len(fields) or fields[idx]!=name):return False
                rooms.add(vav);sensors.add(idx)
                for role,field in (('damper','supply_air_damper_percentage_command'),
                                   ('valve','reheat_valve_percentage_command')):
                    a=zone[role]
                    if (isinstance(a,(bool,np.bool_)) or not isinstance(a,(int,np.integer))
                            or a!=controls[vav][field] or not 0<=a<b.n_continuous
                            or a in actions or a in plant):return False
                    actions.add(a)
        observed={i for i,f in enumerate(fields)
                  if str(f).startswith('VAV_') and str(f).endswith('_zone_air_temperature_sensor')}
        return bool(rooms) and rooms==set(controls) and sensors==observed
    except Exception:
        return False

class _V73PlannerTankGuard(V71TankSafety):
    def prepare(self, baseline, obs, actor):
        old=self.rate_transition_contradictions
        super().prepare(baseline,obs,actor)
        actor._v73_planner_blocked=bool(not self.valid or self.rate_transition_contradictions!=old
            or self.fault_latched or self.outstanding_unverified or self.actual!=self.reference)

def _v73_validate_count_distribution(obj,n):
    if not isinstance(obj,dict) or not obj.get('supported'):return None
    p=np.asarray(obj.get('distribution'),dtype=float)
    values=np.asarray(obj.get('count_values'))
    if (p.ndim!=2 or p.shape[0]!=n or p.shape[1]<1 or values.shape!=(p.shape[1],)
            or not np.array_equal(values,np.arange(p.shape[1]))
            or not np.isfinite(p).all() or np.any(p<0.) or not np.allclose(p.sum(1),1.,atol=2.e-6,rtol=0.)):
        return None
    return p

def _v73_soft_urgency(actor,baseline,people):
    """Same-step V72 selected inference and completed old posterior only."""
    pred=actor._v72_prediction
    if not (actor._v72_ready and actor._v72_called and actor._v72_mapping_owner is baseline
            and actor._v72_room_valid is not None and np.all(actor._v72_room_valid)):
        return None,'v72_unsupported'
    cp=pred.get('count_prediction') if isinstance(pred,dict) else None
    if not isinstance(cp,dict) or not cp.get('supported'):return None,'count_unsupported'
    n=len(actor.response.gain)
    if n<1 or actor._v72_room_valid.shape!=(n,):return None,'room_mapping'
    if (not math.isfinite(float(people)) or float(people)<0.
            or abs(float(people)-round(float(people)))>1.e-5):
        return None,'aggregate'
    count=int(round(float(people)))
    current=cp.get('current');future=cp.get('future_60min')
    p=_v73_validate_count_distribution(current,n);f=_v73_validate_count_distribution(future,n)
    if p is None or f is None:return None,'count_unsupported'
    if (p.shape[1]!=count+1 or current.get('observed_aggregate')!=count
            or tuple(current.get('interval_minutes',()))!=(-5,0)
            or tuple(future.get('interval_minutes',()))!=(55,60)
            or future.get('conditioned_on_future_total') is not False
            or abs(float((p@np.arange(p.shape[1])).sum())-count)>1.e-4):
        return None,'count_contract'
    tick=actor._v72_call_tick
    hist=getattr(getattr(actor._v72_model,'model',None),'trajectory_history',None)
    if (not isinstance(tick,(int,np.integer)) or hist is None or hist._last_tick!=tick):
        return None,'clock'
    slot=tick%288;group=int((tick//288)>=5)
    if (not 1<=slot<=274 or cp.get('observed_slot')!=(slot-1)%288 or hist._group!=group):
        return None,'day_boundary'
    if not all(np.isfinite(v).all() for v in (actor.response.gain,actor.response.sigma,actor.response.last)):
        return None,'thermal_inputs'
    if np.any(np.asarray(actor.response.gain)<=0.) or np.any(np.asarray(actor.response.sigma)<0.):
        return None,'thermal_inputs'
    result=v73_profile_mass(hist._completed[group],n,slot)
    if result is None:return None,'history_support'
    profile,days=result
    weighted=profile*(13.-np.arange(13))[:,None]/13.
    urgency=np.max(weighted,axis=0)*np.clip(1.-f[:,0],0.,1.)
    if not np.isfinite(urgency).all():return None,'history_numeric'
    return dict(urgency=np.clip(urgency,0.,1.),lead_slot=np.argmax(weighted,axis=0),
        matching_complete_days=int(days),forecast_slot=int(slot),
        future60_occupancy_mass=np.clip(1.-f[:,0],0.,1.),
        current_occupancy_mass=np.clip(1.-p[:,0],0.,1.)), 'supported'

def _v73_tighten_band(actor,baseline,sl,current,idle,low,high,urgency,in_service):
    """Only original-demand positive readiness; return None if unsupported."""
    lo,hi=map(float,baseline.comfort)
    arrays=(current,idle,low,high,urgency,np.asarray(actor.response.gain[sl],dtype=float))
    if (hi-lo<=.4 or any(np.asarray(x).shape!=np.asarray(current).shape or not np.isfinite(x).all() for x in arrays)
            or np.any(low>high) or np.any(urgency<0.) or np.any(urgency>1.)):
        return None,'invalid_target'
    g=arrays[-1]
    if np.any(g<=0.):return None,'invalid_target'
    orig=np.clip(np.zeros(len(g)),(low-idle)/g,(high-idle)/g)
    if float(np.max(np.abs(orig)))<.06:return None,'no_native_demand'
    vacant=(low<lo-.5)&(high>hi+.5)
    if actor.tail_safe and any(actor._emergency_risk(current,idle,~vacant,lo,hi,bool(in_service))):
        return None,'native_emergency_guard'
    heating=(orig>.02)&(idle<lo+.10)&(low<lo+.10)
    cooling=(orig<-.02)&(idle>hi-.10)&(high>hi-.10)
    a=np.where(heating,low+np.minimum(.10*urgency,np.maximum(0.,lo+.10-low)),low)
    z=np.where(cooling,high-np.minimum(.10*urgency,np.maximum(0.,high-hi+.10)),high)
    if np.any(a>z) or np.any(a<low) or np.any(z>high):
        return None,'invalid_target'
    new=np.clip(np.zeros(len(g)),(a-idle)/g,(z-idle)/g)
    new_vacant=(a<lo-.5)&(z>hi+.5)
    # Dispatch reconstructs this mask from the final bands. Crossing its
    # threshold can turn a previously acceptable vacant-room temperature
    # into an active-room emergency after the pre-check above.
    if (not np.array_equal(new_vacant,vacant) or np.any((orig==0.)&(new!=0.))
            or np.any(orig*new<0.) or np.any(a-low>.100000000001) or np.any(high-z>.100000000001)):
        return None,'target_contract'
    k=int(np.count_nonzero((a!=low)|(z!=high)))
    if not k:return None,'no_target_change'
    # Native dispatch reconstructs idle from the lower power bound. Recheck
    # its actual post-tightening inputs (including rounding at the threshold).
    if actor.tail_safe:
        dispatch_idle=a-g*((a-idle)/g)
        if any(actor._emergency_risk(current,dispatch_idle,~new_vacant,lo,hi,bool(in_service))):
            return None,'native_emergency_guard'
    return (a,z,k),'tightened'

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._v73_planning_intent=None
        self._v73_planner_diag={}
        self._v73_planner_blocked=True
    def _v73_note(self,k,n=1):
        d=getattr(self,'_v73_planner_diag',None)
        if d is None:self._v73_planner_diag=d={}
        d[k]=d.get(k,0)+int(n)

    def apply(self,b,obs,nominal):
        self._v73_planning_intent=None
        self._v73_planner_diag={}
        return super().apply(b,obs,nominal)

    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        # Same-step V72 targets/inference already executed normally.
        self._v73_planning_intent=None
        if not V73_PLANNER_ENABLED:return low,high
        self._v73_note('decision_hook_calls')
        if not getattr(baseline,'_v73_complete_mapping',False):
            self._v73_note('room_mapping');return low,high
        if getattr(self,'_v73_planner_blocked',True):
            self._v73_note('storage_abstention');return low,high
        try:
            intent,reason=_v73_soft_urgency(self,baseline,people)
            if intent is None:
                self._v73_note(reason);return low,high
            self._v73_planning_intent=intent
            self._v73_note('supported_calls')
            self._v73_note('positive_intent_rooms',np.count_nonzero(intent['urgency']>0.))
            # Do not fake schedule, occupancy or plant context. The native
            # pre-recovery function below handles its own exact bands.
            if not (now and not self.ctx_empty and not self.ctx_eod_off):
                return low,high
            a,z=low.copy(),high.copy()
            changes=0
            for u in baseline.ahus:
                sl=self.slices.get(id(u))
                if sl is None:continue
                q,why=_v73_tighten_band(self,baseline,sl,current[sl],idle[sl],low[sl],high[sl],
                            intent['urgency'][sl],True)
                if q is None:
                    self._v73_note(why);continue
                a[sl],z[sl],k=q
                changes+=k
            if changes:self._v73_note('active_target_rooms',changes)
            return a,z
        except Exception:
            # Optional planner must fail closed without resetting the
            # original V72 observer or changing native storage state.
            self._v73_planning_intent=None
            self._v73_note('planner_exception')
            return low,high

    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        native=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        # Native None/no action and native flush remain exactly unchanged.
        if (not V73_PLANNER_ENABLED or native is None or native[2]
                or self._v73_planning_intent is None):
            return native
        try:
            low,high,flush=native
            q,reason=_v73_tighten_band(self,baseline,sl,current,idle,low,high,
                      self._v73_planning_intent['urgency'][sl],False)
            if q is None:
                self._v73_note(reason);return native
            a,z,k=q
            self._v73_note('recovery_target_rooms',k)
            return a,z,flush
        except Exception:
            self._v73_note('planner_exception')
            return native

class TransferPolicy(TransferPolicy):
    """Causal positive-only readiness; original V72 occupancy still active."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        if V73_PLANNER_ENABLED:
            self.storage_safety=_V73PlannerTankGuard()
            self.baseline._v73_complete_mapping=_v73_complete_zone_map(self.baseline)
        self.v73_planner_statistics={}
    def get_action(self,obs):
        answer=super().get_action(obs)
        for k,v in getattr(self.actor,'_v73_planner_diag',{}).items():
            self.v73_planner_statistics[k]=self.v73_planner_statistics.get(k,0)+int(v)
        return answer
    def get_planning_intent(self):
        """Defensive copy of the last selected actor's causal readiness intent."""
        q=getattr(self.actor,'_v73_planning_intent',None)
        return copy.deepcopy(q) if q is not None else None
