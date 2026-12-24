"""Separate qualified-primary survival admission ablation, NOT utility model.

Keep ALL e119 physical storage and risk code. Only substitute a calibrated
factual native heating-request probability and restricted wait for that
controller's handcrafted recurrence-hours heuristic. This is a demand
proxy, not learned counterfactual useful storage or physically guaranteed
future service. Unqualified/missing predictions exactly use e119's decisions.
No risk or legal cap expansion, target generalization, or early cooldown.
Append after tank_optimizer.py before the common experimental wrapper.
"""
@_TankDataclass(frozen=True)
class TankAdmissionForecast:
    supported: bool
    heat_request_probability_lower: float
    restricted_wait_hours_upper: float
    horizon_ticks: int

    def valid(self):
        return (self.supported is True and
                math.isfinite(self.heat_request_probability_lower) and 0.<=self.heat_request_probability_lower<=1.
                and math.isfinite(self.restricted_wait_hours_upper) and self.restricted_wait_hours_upper>=1./12.
                and isinstance(self.horizon_ticks,(int,np.integer)) and not isinstance(self.horizon_ticks,bool)
                and self.horizon_ticks>=1.)


class LearnedAdmissionSafety(LearnedTankSafety):
    """Uses the primary calibrated demand model only at e119's exact cap."""
    def __init__(self,predictor):
        super().__init__(predictor)
        self._tank_admission_forecast=None
        self.admission_queries=0;self.admission_supported=0;self.admission_unsupported=0
        self.admission_model_hold_steps=0;self.admission_model_decline_steps=0
        self.admission_model_max_gap_K=0.;self.admission_events=[]

    def _cap(self,actor):
        # No model/survival-risk adaptation of the e119 physical cap.
        return V71TankSafety._cap(self,actor)

    def _safe_standby(self,b,obs,actor,active):
        pred=self._tank_admission_forecast
        if pred is None:return V71TankSafety._safe_standby(self,b,obs,actor,active)
        if not self._legal_standby(b,obs,actor,active):return None
        # Heat-request probability is only a learned replacement of the
        # original heuristic p; restricted wait is only its hours proxy.
        # Neither equals expected future heat utility.
        return pred.restricted_wait_hours_upper,pred.heat_request_probability_lower

    def decide(self,b,obs,actor,native):
        self._tank_admission_forecast=None
        # Always preserve baseline when feature/support/data qualification absent.
        if self.supports_stock(b,actor) and self._tank_model_ready:
            c=native['continuous_action'];d=native['discrete_action'];water=b.water_supply;pressure=b.water_pressure
            valves=[z['valve'] for u in b.ahus for z in u['zones']]
            active=bool(d[b.water_run]) and bool(np.any(_v71_decode_flow(c,pressure,valves)>0.))
            native_target=_v71_native(c[water],310.,350.)
            # Only evaluate the learned admission at legal e119-relevant
            # standby floor decisions; do not forecast for active decisions
            # just to count predictions as optimization.
            if (not active and native_target==self.LOW and native_target<self.actual-self.EPS and
                self._legal_standby(b,obs,actor,active) and
                all(_v71_slew(self.reference,native_target,rr,ff)<=self.LOW+self.EPS
                    for rr in self.rate_bounds[0] for ff in self.rate_bounds[1])):
                self.admission_queries+=1
                try:pred=self._tank_predictor.predict(b,obs,actor,native,self._tank_prior_history,self)
                except (ValueError,TypeError,RuntimeError,IndexError,KeyError,AttributeError,ArithmeticError):
                    pred=None;self.learned_proposal_failures+=1
                if isinstance(pred,TankAdmissionForecast) and pred.valid():
                    self._tank_admission_forecast=pred;self.admission_supported+=1
                else:self.admission_unsupported+=1
        before=self.hold_steps
        try:
            # Exact published V71 decision/transaction with ONLY probability
            # and hours substitution through the virtual _safe_standby hook.
            out,target,modified=V71TankSafety.decide(self,b,obs,actor,native)
            pred=self._tank_admission_forecast
            if pred is not None:
                self.learned_queries+=1;self.learned_supported+=1
                if self.hold_steps>before:
                    self.admission_model_hold_steps+=1;self.learned_hold_steps+=1
                    cap=V71TankSafety._cap(self,actor)
                    issued=_v71_native(out['continuous_action'][b.water_supply],310.,350.)
                    self.admission_model_max_gap_K=max(self.admission_model_max_gap_K,issued-self.LOW)
                    self.admission_events.append(dict(tick=self.abs_tick,
                      predicted_heat_request_probability_lower=pred.heat_request_probability_lower,
                      predicted_restricted_wait_hours_upper=pred.restricted_wait_hours_upper,
                      prediction_horizon_ticks=int(pred.horizon_ticks),issued_target_K=issued,
                      unchanged_e119_gap_cap_K=float(cap)))
                else:
                    self.admission_model_decline_steps+=1;self.learned_abstentions+=1
            return out,target,modified
        finally:
            self._tank_admission_forecast=None
