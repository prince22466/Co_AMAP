"""Model-based *positive* standby-retention experiment for V71.

Append after the exact published V71 controller. Only the learned admission
and scalar no-flow target change; existing native dispatch/packing, stock
metadata/rate support, measured-state virtual lane and active backup remain.
No unobserved future states; probabilities are calibrated empirical risks,
not guarantees. Negative (cooler-than-native) readiness reset is separate.
"""
from dataclasses import dataclass as _TankDataclass

@_TankDataclass(frozen=True)
class TankPrediction:
    """Conservative prediction at t, before changing the native action.

    Horizons use five-minute decision ticks. use_lower concerns useful
    natural rejoin during a *rising* native water target, not a causal saving
    derived by editing a bill. wait_hours_upper includes holding time to useful
    rejoin (or the censored prediction horizon); active_gap_steps_upper is an
    empirical upper estimate of expected positive native water service while
    a positive tank difference persists along a frozen native command path.
    Missing/unsupported predictions MUST NOT be converted to optimistic zeros.
    """
    supported: bool
    use_probability_lower: float
    wait_hours_upper: float
    active_gap_steps_upper: float
    # Maximum hypothetical positive difference represented by auxiliary
    # training labels. Runtime may not extrapolate beyond that support.
    label_delta_limit_K: float
    horizon_ticks: int

    def valid(self):
        return (self.supported is True and all(math.isfinite(x) for x in
                (self.use_probability_lower,self.wait_hours_upper,self.active_gap_steps_upper,self.label_delta_limit_K))
                and 0.<=self.use_probability_lower<=1.
                and 0.<=self.wait_hours_upper
                and 0.<=self.active_gap_steps_upper and self.label_delta_limit_K>0.
                and isinstance(self.horizon_ticks,(int,np.integer)) and not isinstance(self.horizon_ticks,bool) and self.horizon_ticks>=1)

@_TankDataclass(frozen=True)
class TankChoice:
    action: np.float32
    issued_K: float
    added_inventory_K_lower: float
    retained_gap_K_upper: float
    expected_saved_heat_kwh_lower: float
    extra_shell_kwh_upper: float
    positive_command_meter_penalty_kwh: float
    expected_value_kwh_lower: float
    estimated_remaining_risk_K_upper: float
    one_interval_gap_cap_K: float
    risk_limited_gap_cap_K: float


def _learned_tank_alpha(ga,water_kw,slo,shi,tmin):
    """Same broad-stock physical coil-error reserve as published V71."""
    mid=.5*(slo+shi)
    return water_kw*ga*max(1.,(shi-slo)/(2.*(tmin-mid)))


def _learned_tank_quantized_floor(target,low,high):
    """Use actual V71 scalar native-normalizer + protobuf f32 decode.

    A target rounded above the admissible physical interval is never emitted.
    Iteration only finds representability, not an optimization parameter.
    """
    if not low<=target<=high:return None
    x=np.float32((target-.5*(low+high))/(.5*(high-low)))
    for _ in range(64):
        if float(x)<-1. or float(x)>1.:return None
        issued=_v71_native(x,low,high)
        if issued<=target:return x,issued
        x=np.nextafter(x,np.float32(-np.inf))
    return None


def choose_positive_tank_retention(*,actual,reference,native_target,rate_bounds,pred,
        water_kw,gain_bound,supply_lo,supply_hi,low,high,eps,budget_K,
        already_used_K,capacity_kwh_per_K,shell_kw_per_K,step_hours,
        admitted_gap_limit=None):
    """Optimize one physical setpoint, only when native is genuinely cooling.

    Consider the no-change native command and exact piecewise-linear
    reachability breakpoints. The objective is conservative expected one-time
    physical sensible heat saved minus extra shell heat and any *positive*
    command-target billing disagreement. Never credit a meter-only saving.
    Before packing project onto hard legal/physical one-tick discrepancy cap,
    worst measured rate corners, and estimated additional cumulative-risk
    reserve. Probability cannot waive the hard same-interval fallback bound.

    The return is a proposal only. The surrounding V71 controller checks
    metadata, no water flow, public no-occupancy standby, measured stock rate
    support, state continuity and decoded action contract; every active backup
    is verified again after actual native serialization.
    """
    if not isinstance(pred,TankPrediction) or not pred.valid():return None
    values=(actual,reference,native_target,water_kw,gain_bound,supply_lo,supply_hi,low,high,
            eps,budget_K,already_used_K,capacity_kwh_per_K,shell_kw_per_K,step_hours)
    if not all(map(math.isfinite,values)) or pred.wait_hours_upper<step_hours:return None
    if not (low<=reference<=actual<=high and low<=native_target<actual
            and 0<water_kw and 0<gain_bound and supply_lo<supply_hi<low<high
            and 0<eps and 0<budget_K and 0<=already_used_K<budget_K
            and 0<capacity_kwh_per_K and 0<=shell_kw_per_K and 0<step_hours):return None
    try:
        rates=[(float(rr),float(ff)) for rr in rate_bounds[0] for ff in rate_bounds[1]]
    except (ValueError,TypeError,IndexError):return None
    if not rates or not all(0.<rr<=5. and 0.<ff<=5. for rr,ff in rates):return None
    alpha=_learned_tank_alpha(gain_bound,water_kw,supply_lo,supply_hi,low)
    if not math.isfinite(alpha) or alpha<=0.:return None
    reserve=budget_K-already_used_K
    # The worst-one-step reserve derived from e119 is always hard. Expected
    # active-gap duration may relax ONLY the all-18-step precaution; never
    # borrow from a missing or censored prediction.
    one_cap=min(min(rr for rr,ff in rates),min(ff for rr,ff in rates),budget_K/alpha)-6.*eps
    count=max(1.,pred.active_gap_steps_upper)
    risk_cap=min(one_cap,pred.label_delta_limit_K,reserve/(alpha*count)-6.*eps)
    if admitted_gap_limit is not None:
        if not math.isfinite(admitted_gap_limit) or admitted_gap_limit<0.:return None
        # The existing spell's physical contingency is immutable. A future
        # predictor cannot enlarge an already outstanding stored difference.
        risk_cap=min(risk_cap,admitted_gap_limit)
    if risk_cap<=eps:return None
    ref_next=[_v71_slew(reference,native_target,rr,ff) for rr,ff in rates]
    act_native=[_v71_slew(actual,native_target,rr,ff) for rr,ff in rates]
    # Do not let a predicted release request pretend that actual tank can
    # cool faster than the virtual one. Native continuation remains legal.
    natural_gaps=[a-r for a,r in zip(act_native,ref_next)]
    if min(natural_gaps)<-eps or max(natural_gaps)>risk_cap+eps:return None
    # No heating during standby: select a legal target between current native
    # target and actual measured T, respecting every corner's achievable gap.
    high_target=min(actual,min(r+risk_cap for r in ref_next),high)
    if high_target<=native_target:return None
    # The objective is linear within each branch of the min/max slew maps.
    # Include their exact breakpoints and legal cap; no hand-tuned action grid.
    points={native_target,high_target}
    points.update(max(native_target,min(high_target,a)) for a in act_native)
    points.update(max(native_target,min(high_target,actual-ff)) for rr,ff in rates)
    best=None
    for target in sorted(points):
        packed=_learned_tank_quantized_floor(target,low,high)
        if packed is None:continue
        command,issued=packed
        if not native_target<issued<=actual:continue
        act_next=[_v71_slew(actual,issued,rr,ff) for rr,ff in rates]
        gap=[t-r for t,r in zip(act_next,ref_next)]
        adds=[t-a for t,a in zip(act_next,act_native)]
        g=max(gap);added=min(adds)
        if min(gap)<-eps or g>risk_cap+eps or added<=eps:continue
        gain=pred.use_probability_lower*capacity_kwh_per_K*added
        shell=shell_kw_per_K*added*pred.wait_hours_upper
        # Physical shell cost is already counted. Account conservatively for
        # positive extra target-vs-actual meter term, never take a credit.
        penalty=shell_kw_per_K*max(0.,issued-native_target-added)*step_hours
        net=gain-shell-penalty
        risk=already_used_K+alpha*g*count
        if not math.isfinite(net) or net<=0. or risk>budget_K+1e-12:continue
        obj=TankChoice(command,issued,added,g,gain,shell,penalty,net,risk,one_cap,risk_cap)
        if best is None or (obj.expected_value_kwh_lower,-obj.issued_K)>(best.expected_value_kwh_lower,-best.issued_K):
            best=obj
    return best


class LearnedTankSafety(V71TankSafety):
    """Learned opportunity selector on the published V71 safety mechanism.

    The predictor interface is side-effect-free on repeated/rollback dispatch:
    .predict(baseline, physical_obs, final_native_actor, native_action,
             prior_issued_actions, storage_safety) -> TankPrediction.
    Native observer/action history is retained only in this scenario, not
    externally mutable during the V71 speculative actor lane. Predictor
    feature-state contract is finalized with the training package.
    """
    def __init__(self,predictor):
        super().__init__()
        self._tank_predictor=predictor
        self._tank_history=[]
        self._tank_prior_history=()
        self._tank_model_ready=True # synthetic stateless test predictor; deployed wrapper waits for commit
        self._tank_mode=None  # baseline or learned outstanding spell
        self._tank_guard='baseline'
        self._tank_admitted_cap=0.
        self._tank_spell_peak_K=0.
        self._tank_expiry_tick=None
        self._tank_expiry_latched=False
        self._tank_last_tick=None
        self._tank_last_valid=False
        self.learned_queries=0;self.learned_supported=0;self.learned_abstentions=0
        self.learned_commits=0;self.learned_commit_failures=0
        self.learned_proposal_failures=0;self.learned_context_releases=0
        self.learned_hold_steps=0;self.learned_hold_spells=0
        self.learned_positive_retention_ticks=0;self.learned_step_prevented_cooling_kwh_proxy=0.
        self.learned_new_peak_inventory_kwh=0.
        self.learned_max_admitted_gap_K=0.;self.learned_max_expected_risk_K=0.
        self.learned_max_actual_gap_K=0.
        self.learned_active_gap_steps=0;self.learned_compensated_active_steps=0
        self.learned_unprotected_active_gap_steps=0;self.learned_unverified_steps=0
        self.learned_cumulative_overshoot_steps=0;self.learned_max_cumulative_overshoot_K=0.
        self.learned_horizon_expiry_violations=0;self.learned_expired_gap_steps=0
        self.learned_native_continuation_steps=0
        self.learned_estimated_positive_value_kwh_sum_proxy=0.
        self.learned_events=[]

    def prepare(self,b,obs,actor):
        old_tick=self.tick;old_valid=self.valid
        was_learned=self._tank_mode=='learned'
        old_unverified=self.unverified_steps+self.reference_mismatch_steps
        super().prepare(b,obs,actor)
        if was_learned:
            self.learned_unverified_steps+=self.unverified_steps+self.reference_mismatch_steps-old_unverified
            if self.actual is not None and self.reference is not None and math.isfinite(self.actual) and math.isfinite(self.reference):
                measured_gap=self.actual-self.reference
                self.learned_max_actual_gap_K=max(self.learned_max_actual_gap_K,measured_gap)
                # Auxiliary labels only cover a fixed no-new-hold native
                # path through a frozen horizon. If that path does not
                # converge in time, keep mandatory same-target backup,
                # never grant another learned storage spell, and disqualify.
                if (self._tank_expiry_tick is not None and self.abs_tick is not None
                        and measured_gap>self.EPS and self.abs_tick>self._tank_expiry_tick):
                    self.learned_expired_gap_steps+=1
                    if not self._tank_expiry_latched:
                        self._tank_expiry_latched=True;self.learned_horizon_expiry_violations+=1
                        self.hold_disabled=True
        adjacent=(self.tick is not None and old_tick is not None and
                  (self.tick-old_tick)%self.WEEK==1 and old_valid and self.valid)
        if not adjacent:
            self._tank_history.clear()
            if callable(getattr(self._tank_predictor,'reset',None)):
                self._tank_predictor.reset()
                self._tank_model_ready=False
        # Freeze previous actual actions for both predictive peek before action
        # and final causal commit after native V71 + any rollback dispatch.
        self._tank_prior_history=tuple(self._tank_history)
        if self.actual is None or self.reference is None or not self.valid or self.actual-self.reference<=self.EPS:
            self._tank_mode=None;self._tank_admitted_cap=0.
            self._tank_spell_peak_K=0.
            self._tank_expiry_tick=None
            self._tank_expiry_latched=False
        self._tank_last_tick=self.tick;self._tank_last_valid=self.valid

    def _drop_support(self):
        super()._drop_support()
        if hasattr(self,'_tank_history'):self._tank_history.clear()
        if hasattr(self,'_tank_prior_history'):self._tank_prior_history=()
        if callable(getattr(getattr(self,'_tank_predictor',None),'reset',None)):
            self._tank_predictor.reset()
            self._tank_model_ready=False

    def _safe_standby(self,b,obs,actor,active):
        if self._tank_guard=='learned-backup':return None
        return super()._safe_standby(b,obs,actor,active)

    def _cap(self,actor):
        if self._tank_guard=='learned-backup':return self._tank_admitted_cap
        return super()._cap(actor)

    def _fallback(self,b,obs,actor,native):
        self._tank_guard='baseline'
        gap=max(0.,self.actual-self.reference) if self.actual is not None and self.reference is not None else 0.
        result,target,modified=super().decide(b,obs,actor,native)
        if modified is True and gap<=self.EPS:self._tank_mode='baseline'
        return result,target,modified

    def _continue_native(self,b,obs,actor,native):
        # Reuse exact e119 active compensation and native same-command
        # nonexpansive rejoin, with the original immutable hard admission cap.
        self._tank_guard='learned-backup'
        prior=(self.active_gap_steps,self.compensated_active_steps,self.unprotected_active_gap_steps)
        try:
            result=super().decide(b,obs,actor,native)
            self.learned_active_gap_steps+=self.active_gap_steps-prior[0]
            self.learned_compensated_active_steps+=self.compensated_active_steps-prior[1]
            self.learned_unprotected_active_gap_steps+=self.unprotected_active_gap_steps-prior[2]
            excess=max(0.,self.spell_model_bound_K-float(actor.base_margin))
            if excess>0.:
                self.learned_cumulative_overshoot_steps+=1
                self.learned_max_cumulative_overshoot_K=max(self.learned_max_cumulative_overshoot_K,excess)
            return result
        finally:self._tank_guard='baseline'

    def _legal_standby(self,b,obs,actor,active):
        # Keep e119 standby physical operating envelope; explicitly
        # remove its handcrafted hours/probability and two heating-day
        # opportunity heuristics. Only the predictor prices the opportunity.
        if active or self.hold_disabled or not self.supports_stock(b,actor):return False
        f=b.fields
        now,soon,people=(self._value(obs,f.get(k)) for k in ('comfort_mode_now','comfort_mode_soon','num_occupants'))
        if not all(map(math.isfinite,(now,soon,people))) or now!=0. or soon!=0. or people!=0.:return False
        if actor.response is None or actor.response.material_forecast is None:return False
        current,idle=map(np.asarray,actor.response.material_forecast)
        if not np.isfinite(current).all() or not np.isfinite(idle).all() or not np.isfinite(actor.response.sigma).all():return False
        lower=b.comfort[0]-14.
        if np.any(np.minimum(current,idle)-lower <= np.abs(idle-current)+actor.response.sigma+actor.base_margin):return False
        return True

    def decide(self,b,obs,actor,native):
        # Do not change the existing e119 path during a baseline spell.
        if self._tank_mode=='baseline':return self._fallback(b,obs,actor,native)
        c=native['continuous_action'];d=native['discrete_action']
        if not self.supports_stock(b,actor):return self._fallback(b,obs,actor,native)
        water=b.water_supply;pressure=b.water_pressure
        valves=[z['valve'] for u in b.ahus for z in u['zones']]
        if c.dtype!=np.float32 or d.dtype!=np.int32 or not np.isfinite(c).all() or np.any(abs(c)>1.) or not np.all((d==0)|(d==1)):
            return self._fallback(b,obs,actor,native)
        native_target=_v71_native(c[water],310.,350.)
        active=bool(d[b.water_run]) and bool(np.any(_v71_decode_flow(c,pressure,valves)>0.))
        t=self.actual;ref=self.reference;gap=max(0.,t-ref)
        if gap>self.EPS:
            if self._tank_mode!='learned':
                # Unknown provenance: do not reclassify a native safety state.
                return self._fallback(b,obs,actor,native)
            # Fixed native-command scalar training path: precisely ONE new
            # positive retention admission at a factual zero-gap anchor.
            # After admission, always follow native water targets with
            # existing packed active backup. Repeated floor holds or
            # re-optimizing on a retained counterfactual state would not
            # match the auxiliary label, resetting its risk horizon.
            self.learned_native_continuation_steps+=1
            self.learned_context_releases+=int(not active)
            return self._continue_native(b,obs,actor,native)
        if active or native_target>=t or not self._legal_standby(b,obs,actor,active):
            return self._fallback(b,obs,actor,native)
        if not self._tank_model_ready:
            return self._fallback(b,obs,actor,native)
        self.learned_queries+=1
        try:
            pred=self._tank_predictor.predict(b,obs,actor,native,self._tank_prior_history,self)
        except (ValueError,TypeError,RuntimeError,IndexError,KeyError,AttributeError,ArithmeticError):
            pred=None
            self.learned_proposal_failures+=1
        if not isinstance(pred,TankPrediction) or not pred.valid():
            return self._fallback(b,obs,actor,native)
        self.learned_supported+=1
        choice=choose_positive_tank_retention(actual=t,reference=ref,native_target=native_target,
            rate_bounds=self.rate_bounds,pred=pred,water_kw=actor.WATER,gain_bound=self.GAIN_BOUND,
            supply_lo=self.S_LO,supply_hi=self.S_HI,low=self.LOW,high=self.HIGH,eps=self.EPS,
            budget_K=float(actor.base_margin),already_used_K=float(self.spell_model_bound_K),
            capacity_kwh_per_K=self.C,shell_kw_per_K=self.UA,step_hours=1./12.)
        if choice is None:
            self.learned_abstentions+=1
            # Supported learned model evaluated and chose no new positive
            # retention. Don't silently overwrite the learned choice with
            # e119's original heuristic. The native action is untouched.
            self._observe_day(b,obs,active)
            return native,native_target,False
        # Only the actual no-flow water target changes. The optimizer already
        # simulated all native packed state corners; no command-billing-only
        # edit can pass. Retain the immutable one-step hard pass for backup.
        out={k:v.copy() for k,v in native.items()};out['continuous_action'][water]=choice.action
        self._observe_day(b,obs,active)
        if gap<=self.EPS:
            self._tank_mode='learned'
            # The physical active backup reserve may not change when a model
            # is recalibrated or loses support during an outstanding gap.
            self._tank_admitted_cap=choice.one_interval_gap_cap_K
            self._tank_expiry_tick=self.abs_tick+int(pred.horizon_ticks)
            self._tank_expiry_latched=False
            self.hold_spells+=1;self.learned_hold_spells+=1
            self.held_inventory_once_kwh+=self.C*choice.retained_gap_K_upper
        self.hold_steps+=1;self.learned_hold_steps+=1
        self.learned_positive_retention_ticks+=1
        # A floor hold can prevent the very SAME sensible inventory from
        # being cooled at many successive ticks. This repeated proxy is not
        # additive savings. Report only newly increased spell-peak inventory
        # separately and use actual paired physical receipts for net savings.
        self.learned_step_prevented_cooling_kwh_proxy+=self.C*choice.added_inventory_K_lower
        peak_increment=max(0.,choice.retained_gap_K_upper-self._tank_spell_peak_K)
        self.learned_new_peak_inventory_kwh+=self.C*peak_increment
        self._tank_spell_peak_K=max(self._tank_spell_peak_K,choice.retained_gap_K_upper)
        self.prevented_step_cooling_kwh_proxy+=self.C*choice.added_inventory_K_lower
        self.learned_max_admitted_gap_K=max(self.learned_max_admitted_gap_K,choice.retained_gap_K_upper)
        self.learned_max_expected_risk_K=max(self.learned_max_expected_risk_K,choice.estimated_remaining_risk_K_upper)
        self.learned_estimated_positive_value_kwh_sum_proxy+=choice.expected_value_kwh_lower
        self.events.append((self.abs_tick,'LEARNED_HOLD',t,ref,choice.issued_K,choice.retained_gap_K_upper))
        self.learned_events.append(dict(tick=self.abs_tick,actual_K=t,reference_K=ref,native_target_K=native_target,
            issued_target_K=choice.issued_K,incremental_inventory_K_lower=choice.added_inventory_K_lower,
            planned_gap_K_upper=choice.retained_gap_K_upper,probability_use_lower=pred.use_probability_lower,
            wait_hours_upper=pred.wait_hours_upper,active_gap_steps_upper=pred.active_gap_steps_upper,
            predicted_expected_value_kwh_lower=choice.expected_value_kwh_lower,
            expected_risk_K_upper=choice.estimated_remaining_risk_K_upper,
            training_label_delta_limit_K=pred.label_delta_limit_K,prediction_horizon_ticks=int(pred.horizon_ticks),frozen_expiry_tick=int(self._tank_expiry_tick)))
        return out,native_target,True

    def finish(self,b,action,native_target,modified):
        super().finish(b,action,native_target,modified)
        if self.valid:
            self._tank_history.append({k:np.asarray(v).copy() for k,v in action.items()})
            del self._tank_history[:-2]
        else:self._tank_history.clear()

    def commit_final_observation(self,b,obs,actor):
        """One commit per gateway action, AFTER the actual selected native actor.

        A stateful predictor must use a pure peek in predict() and commit
        only this final causal row. If V71 rolls back a speculative actor,
        the caller supplies the new final actor. It retains previous issued
        action history, not the action just selected. Missing/corrupt capture
        disables model-directed admission until valid causal state resumes;
        the safety backup is not abandoned on an outstanding gap.
        """
        commit=getattr(self._tank_predictor,'commit',None)
        if not callable(commit):return
        self.learned_commits+=1
        try:
            ok=commit(b,obs,actor,self._tank_prior_history,self)
            self._tank_model_ready=(ok is True)
        except (ValueError,TypeError,RuntimeError,IndexError,KeyError,AttributeError,ArithmeticError):
            self.learned_commit_failures+=1
            self._tank_model_ready=False
            reset=getattr(self._tank_predictor,'reset',None)
            if callable(reset):reset()

    def report(self):
        # Don't serialize model, private observed action vectors or arbitrary
        # predictor state. All safety counters and public diagnostic are normal
        # JSON-compatible values. Native base report excludes previous/days.
        result={k:v for k,v in vars(self).items() if k not in ('previous','days')
                and not k.startswith('_tank_')}
        summarize=getattr(self._tank_predictor,'report',None)
        if callable(summarize):result['tank_predictor_diagnostics']=summarize()
        return result
