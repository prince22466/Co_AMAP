"""V75 bounded exact-model diagnostic for dense resource rejection.

Uses the same frozen learned transition weights and full 0..N count support,
but evaluates each room's temporary joint tensor independently. No HVAC
permission is derived from this fallback; its output is in a separate field.
The original 256 MiB / two-billion estimated-work ceilings remain unchanged.
"""
from types import SimpleNamespace

V75_STREAM_ENABLED = True
# Research-only diagnostic is opt-in: a sustained 60 ms/step is costly
# when its output cannot authorize HVAC. Native fallback remains enabled.
V75_STREAM_DIAGNOSTIC_ENABLED = False


def v75_stream_transition(prior, N0, N1, context, model, likelihood=None):
    """Same factorized fixed-lag transition; bounded roomwise intermediates.

    Recompute one room at a time for the signed-event conditioning pass and
    the present-count conditioning pass. The latter is still conditioned on
    the actual public aggregate; never impose per-room population caps.
    """
    R, N0, N1 = len(prior), int(N0), int(N1)
    if N1 == 0:
        return np.ones((R, 1)), True
    q0 = np.asarray(prior, float)
    if q0.shape != (R, N0+1):
        raise ValueError('scaled prior shape mismatch')
    old = np.arange(N0+1)
    d = np.arange(N1+1)[None, :] - old[:, None]
    idx = d + N0
    K = np.maximum(np.abs(d)-1, 0)
    neg, pos, zero = d < 0, d > 0, d == 0
    mg = np.arange(1, N0+1)

    def room_joint(i):
        base = np.broadcast_to(np.asarray(context[i]), (N0+1, context.shape[-1]))
        p, ln, lp = sign_rates(model, state_features(base, old))
        p = p.copy()
        p[0, 0] = 0.
        p /= p.sum(-1, keepdims=True)
        neg_norm = np.ones(N0+1)
        if N0:
            dep = np.exp(np.clip(log_poisson(mg[None, :]-1, ln[:, None]), -700., 0.)) * (mg[None, :] <= old[:, None])
            neg_norm = np.where(old > 0, np.maximum(dep.sum(-1), 1e-300), 1.)
        wneg = np.exp(np.clip(log_poisson(K, ln[:, None]), -700., 0.)) / neg_norm[:, None]
        wpos = np.exp(np.clip(log_poisson(K, lp[:, None]), -700., 0.))
        joint = q0[i, :, None] * (p[:, 0, None]*wneg*neg + p[:, 1, None]*zero + p[:, 2, None]*wpos*pos)
        if likelihood is not None:
            joint *= np.asarray(likelihood)[i, idx]
        return joint

    ev = np.empty((R, N0+N1+1))
    # bincount sums the very same signed diagonals as the dense loop; only
    # floating-point reduction order can differ.
    for i in range(R):
        ev[i] = np.bincount(idx.ravel(), weights=room_joint(i).ravel(), minlength=ev.shape[1])
    conditioned = fast_condition(ev, N1-N0+R*N0) if N0 else None
    scale = np.divide(conditioned, ev, out=np.zeros_like(ev), where=ev>0) if conditioned is not None else None
    present_factor = np.empty((R,N1+1))
    for i in range(R):
        j = room_joint(i)
        if scale is not None:
            j *= scale[i,idx]
        present_factor[i] = j.sum(0)
    present = fast_condition(present_factor,N1)
    if present is None:
        return initial_dist(R,N1), False
    return present, True


def v75_stream_future(prior, context, model):
    """Evaluate the unchanged learned future summary on one room at a time."""
    R = len(prior)
    p0, mu, joint = (np.empty(R) for _ in range(3))
    for i in range(R):
        a,b,c = future_summary(prior[i:i+1],context[i:i+1],model)
        p0[i],mu[i],joint[i] = a[0],b[0],c[0]
    return p0,mu,joint


def v75_stream_envelope(model, R, N, limits=FINAL_RESOURCE_LIMITS):
    """Conservative estimate, not measured RSS or a wall-clock guarantee.

    Keep global conditioning and posterior state in full, but reserve dense
    workspace for one room only. Double the original transition-work budget
    estimate (two roomwise passes), rather than claiming that faster diagonal
    binning gives permission to raise the workload cap.
    """
    if R < 1 or not v72_valid_total(N):
        return False, {'reason':'invalid_public_total_or_geometry'}
    R,N = int(R),int(round(N))
    pairs=[]
    if model.prev_total is not None: pairs.append((int(model.prev_total),N))
    if model.older_total is not None and model.prev_total is not None: pairs.append((int(model.older_total),int(model.prev_total)))
    pairs.append((N,N))
    peak=0; work=0
    for a,b in pairs:
        Q=a+b+1;target=max(0,b-a+R*a)
        # One-room dense transition, full-size signed and present DP, and
        # generous global feature/factor/copy allowance. No R-by-P joint bank.
        peak += transition_work(1,a,b)[0] + 8*(16*(R+1)*(target+1)+16*(R+1)*(b+1)+128*R*(a+b+2)+64*R*Q)
        work += 2*transition_work(R,a,b)[1]
    peak += initial_and_future_work(1,N)[0] + 8*256*R*(N+1) + 4*1024*1024
    work += initial_and_future_work(R,N)[1]
    ready = peak<=limits['estimated_peak_working_bytes'] and work<=limits['estimated_signed_conditioning_work']
    return ready, {'reason':'scaled_diagnostic_supported' if ready else 'scaled_resource_envelope',
                   'estimated_peak_working_bytes':peak, 'estimated_signed_conditioning_work':work}


class V75ScaledDiagnostic(LearnedStateFilter):
    """Independent scale-degraded observer; never computes admission scores."""

    def step_prepared(self,event,event_support,context,N,ok=True):
        if not ok:
            self.reset()
            return None
        N=int(round(N));R=len(event)
        actual_ok=True
        if self.prev_total is None:
            now=initial_dist(R,N)
            self.p_lag=now;self.prev_total=N;self.prev_context=context.copy()
        else:
            if self.older_total is None:
                previous=self.p_lag
            else:
                like=observation_likelihood(self.art['event_model'],event,event_support,self.older_total,self.prev_total,float(self.art['likelihood_strength']))
                previous,k=v75_stream_transition(self.p_lag,self.older_total,self.prev_total,self.older_context,self.art['transition_model'],like)
                actual_ok &= k
            now,k=v75_stream_transition(previous,self.prev_total,N,self.prev_context,self.art['transition_model'])
            actual_ok &= k
            self.p_lag=previous;self.older_total=self.prev_total;self.older_context=self.prev_context.copy();self.prev_total=N;self.prev_context=context.copy()
        pn=now[:,0];mu=now@np.arange(N+1)
        pa,fa,pj=v75_stream_future(now,context,self.art['future_model'])
        valid=bool(actual_ok and np.isfinite(now).all() and np.all(now>=0) and np.allclose(now.sum(1),1.,atol=1.e-7,rtol=0) and abs(float(mu.sum())-N)<=1.e-7*max(1,N))
        if not valid:
            self.reset()
            return None
        return {'posterior':now,'expected_count_now':mu,'raw_p0':pn,'raw_p_action':pa,'raw_p_joint':pj,'expected_count_action':fa,
                'room_evidence_supported':np.asarray(event_support,bool).copy(),'aggregate':N,
                'supported':True,'controller_uses_prediction':False,'admission_authorized':False}


class V75ScalingBackend(V72TrajectoryBackend):
    """V72 dense path unchanged; oversized frames use independent diagnostics.

    Proactively inspect the same steady-history bound: otherwise a large
    stable building alternates between initial predictions and resource
    rejection/reset. Reenter dense only after both current and steady bounds
    are safe, starting a fresh causal observer. No fallback count estimate is
    passed to the V73/V74 planner, nor any learned room vacancy admission.
    """

    def __init__(self, artifact):
        super().__init__(artifact)
        self._scaled = V75ScaledDiagnostic(artifact['base_filter'])
        self._scaled_active=False
        self._scaled_key=None
        self._scaled_tick=None

    def reset(self):
        super().reset()
        self._scaled.reset()
        self._scaled_active=False
        self._scaled_key=None
        self._scaled_tick=None

    def _scaled_result(self,R,resource,diagnostic):
        z=np.zeros(R,float)
        return {'supported':False,'room_supported':np.zeros(R,bool),'admit_vacant':np.zeros(R,bool),
                'p_vacant_now':z.copy(),'p_vacant_action':z.copy(),'p_joint_vacant':z.copy(),
                'p_vacant_now_count_distribution':z.copy(),'admission_score':z.copy(),
                'expected_count_now':z.copy(),'expected_count_action':z.copy(),
                'p_building_occupied_action':None,'p_opening_within_30m':None,
                'opening_applicable':False,'opening_deployment_enabled':False,
                'vacancy_now':z.copy(),'vacancy_action':z.copy(),'threshold':self.threshold,
                'resource_diagnostic':resource,
                'count_prediction':self.model._unsupported_prediction('dense_resource_guard'),
                'v75_scaled_prediction':diagnostic}

    def step(self,X,G,raw_schedule=None,*,room_ids=None,reset=False):
        if not V75_STREAM_ENABLED:
            return super().step(X,G,raw_schedule=raw_schedule,room_ids=room_ids,reset=reset)
        if reset:
            self.reset()
        R=len(X)
        try:
            N=float(G[0])
            valid_total=(np.shape(X)==(R,len(ROOM_FEATURES)) and np.shape(G)==(len(GLOBAL_FEATURES),) and v72_valid_total(N))
        except (ValueError,TypeError,IndexError,OverflowError):
            valid_total=False
        if not valid_total or R<1:
            if self._scaled_active: self.reset()
            return super().step(X,G,raw_schedule=raw_schedule,room_ids=room_ids,reset=False)
        # The exact prior G feature contract: headcount_gateway at index 0,
        # confirmed by GLOBAL_FEATURES. Guard arrays before any dense allocation.
        if GLOBAL_FEATURES[0]!='headcount_gateway':
            raise ValueError('unexpected global feature order')
        current_ready,current_d=resource_envelope(self.model.base,R,N)
        # Check the literal old guard for two preceding stages with stable N.
        # This is an engineering envelope, not a population limit.
        steady=SimpleNamespace(prev_total=int(round(N)),older_total=int(round(N)))
        steady_ready,steady_d=resource_envelope(steady,R,N)
        if current_ready and steady_ready:
            if self._scaled_active:
                self.reset()
            return super().step(X,G,raw_schedule=raw_schedule,room_ids=room_ids,reset=False)
        if not self._scaled_active:
            super().reset()
            self._scaled.reset()
            self._scaled_active=True
        diagnostic={'supported':False,'controller_uses_prediction':False,'admission_authorized':False}
        resource={**(steady_d if not steady_ready else current_d), 'dense_current':current_d,
                  'dense_steady':steady_d,'scaled_diagnostic_only':True}
        if not V75_STREAM_DIAGNOSTIC_ENABLED:
            self._scaled.reset();self._scaled_key=None;self._scaled_tick=None
            diagnostic['reason']='scaled_diagnostic_disabled'
            return self._scaled_result(R,resource,diagnostic)
        try:
            key=self.model._room_key(X,room_ids)
            tick=self.model._public_tick(G,np.isfinite(G))
            if tick is None:
                raise ValueError('invalid scaled clock')
            if (self._scaled_key!=key or self._scaled_tick is None or
                (tick-self._scaled_tick)%(7*288)!=1):
                self._scaled.reset()
            self._scaled_key=key;self._scaled_tick=tick
            ready,diag=v75_stream_envelope(self._scaled,R,N)
            diagnostic['resource_diagnostic']=diag
            if ready:
                e,s,c,total,ok=self._scaled.features.step(X,G,raw_schedule=raw_schedule)
                p=self._scaled.step_prepared(e,s,c,total,ok)
                if p is not None:
                    # Expose only count expectation vectors / raw marginal
                    # zero mass, not a potentially large history or authority.
                    diagnostic.update({k:v.copy() if isinstance(v,np.ndarray) else v for k,v in p.items() if k!='posterior'})
                else:
                    diagnostic['reason']='scaled_conditioning_or_input_unsupported'
            else:
                self._scaled.reset()
        except (ValueError,TypeError,IndexError,KeyError,AttributeError,ArithmeticError,MemoryError) as exc:
            self._scaled.reset();self._scaled_key=None;self._scaled_tick=None
            diagnostic['reason']='scaled_diagnostic_exception'
            diagnostic['error_type']=type(exc).__name__
        return self._scaled_result(R,resource,diagnostic)


# No fallback prediction can authorize HVAC. This is an exact-model
# diagnostic of an otherwise unsupported input, not a fitted new surrogate.
V72Backend = V75ScalingBackend


class TransferPolicy(TransferPolicy):
    def get_scaling_prediction(self):
        """Diagnostic-only scaled fallback output, separate from planner API."""
        last=getattr(self.actor,"_v72_last",None)
        pred=last.get("prediction") if last else None
        return copy.deepcopy(pred.get("v75_scaled_prediction")) if pred else None
