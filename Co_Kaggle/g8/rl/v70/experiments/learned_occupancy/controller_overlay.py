# Deployment extension appended after original V68 or frozen retention-only V70.
# The build script inserts OCCUPANCY_ARTIFACT and OCCUPANCY_MODE before this class.
class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        contract=capture_predict_inputs(self,skip_adapt)
        value=super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        self._occ_predict_contract=finish_prediction(contract,value,len(self.gain))
        return value

def apply_occupancy_veto(lo,hi,comfort,sigma,base_margin,sigma_mult,score,threshold,enabled):
    """Pure target projection: native inferred vacancy -> ordinary band on rejection.
    Never restore the previously widened band for a rejected supported room.
    Other target arrays are preserved exactly.
    """
    floor,ceiling=comfort
    lo=np.asarray(lo);hi=np.asarray(hi);sig=np.asarray(sigma)
    inferred=(lo<floor-.5)&(hi>ceiling+.5)
    valid=np.isfinite(sig)
    accepted=inferred&(np.asarray(score)>=threshold)&valid
    retract=inferred&~accepted&valid if enabled else np.zeros_like(inferred)
    margin=np.minimum(min(.10,(ceiling-floor)/2),
                      np.maximum(0.,base_margin+sigma_mult*sig))
    return np.where(retract,floor+margin,lo),np.where(retract,ceiling-margin,hi),inferred,accepted,retract


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Trained causal occupancy model; may only veto native vacancy widening.

    Preserve native inferred counts, service decision, safety and physical
    dispatch. Recompute the probabilistic evidence on every gateway call. A
    separate near-action prediction accounts for the measured two-tick label
    delay. If the model or aggregate observation is unsupported, use native
    behavior; no private label/simulator meter, room identity, or future data.
    """
    def reset(self):
        super().reset()
        self._occ_builder=CausalFeatures(ROOM_FEATURES,GLOBAL_FEATURES)
        self._occ_family=OCCUPANCY_ARTIFACT['family']
        self._occ_models=OccupancyInference(OCCUPANCY_ARTIFACT['models']['x'])
        self._occ_event_features=EventFeatures(ROOM_FEATURES,GLOBAL_FEATURES) if self._occ_family=='event' else None
        self._occ_event=LearnedEventFilter(OCCUPANCY_ARTIFACT['models']['event']) if self._occ_family=='event' else None
        self._occ_hist=[]
        self._occ_prev_people=math.nan
        self._occ_tick=None
        self._occ_prediction=None
        self._occ_veto_steps=0
        self._occ_veto_rooms=0
        self._occ_supported_steps=0
        self._occ_unsupported_steps=0
        # The current observation and immutable public building mapping may have
        # been assigned by apply immediately before the native first reset.

    def apply(self,b,obs,nominal):
        hod,dow=self._decode_time(b,obs)
        tick=288*dow+round(12*hod)%288 if dow is not None and math.isfinite(hod) else None
        if (self._occ_tick is None or tick is None
                or (tick-self._occ_tick)%(7*288)!=1 or self.baseline is not b):
            self._occ_builder.reset();self._occ_models.reset()
            if self._occ_event_features:self._occ_event_features.reset();self._occ_event.reset()
            self._occ_hist=[];self._occ_prev_people=math.nan
        if getattr(self,'_occ_mapping_owner',None) is not b:
            try:self._occ_mapping=static_actor_mapping(self,b)
            except (ValueError,TypeError,KeyError,AttributeError,IndexError):self._occ_mapping=None
            self._occ_mapping_owner=b
        self._occ_observation=obs
        result=super().apply(b,obs,nominal)
        self._occ_tick=tick
        if self.response is not None:
            # Native output normalization: same representation as collector
            # validate_action, no post-action evaluator values.
            self._occ_hist.append((np.asarray(result['continuous_action'],dtype=np.float32).copy(),
                                   np.asarray(result['discrete_action'],dtype=np.int32).copy()))
            self._occ_hist=self._occ_hist[-2:]
            self._occ_prev_people=float(self.ctx_people) if math.isfinite(self.ctx_people) else math.nan
        return result

    def targets(self,b,now,soon,people):
        self._occ_prediction=None;self._occ_verification=None;pred=None
        r=self.response;contract=getattr(r,'_occ_predict_contract',None)
        if contract is not None and self._occ_mapping is not None:
            # This extraction happens BEFORE native targets, exactly as in the
            # offline supervised collector (day_steps & native count not advanced).
            try:
                X,G=features_from_actor(self,b,self._occ_observation,now,soon,people,contract,
                                        self._occ_prev_people,self._occ_hist,self._occ_mapping)
                a,_=self._occ_builder.one(X,np.isfinite(X),G,np.isfinite(G))
                p_now,p_action,ok=self._occ_models.step(a,float(people))
                if self._occ_event is not None:
                    ev,support=self._occ_event_features.one(X,np.isfinite(X),G,np.isfinite(G))
                    raw_now,raw_action,ok=self._occ_event.step(ev,float(people),support)
                    beta=float(OCCUPANCY_ARTIFACT['models']['event']['future_direct_mix'])
                    p_now=raw_now;p_action=(1.-beta)*raw_action+beta*p_action
                if ok and np.isfinite(p_now).all() and np.isfinite(p_action).all():
                    score=np.minimum(p_now[:,0],p_action[:,0])
                    pred=(p_now,p_action,score)
                    self._occ_prediction=pred
                    self._occ_supported_steps+=1
            except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
                # Unsupported feature/aggregate contract: preserve native
                # controller, issue no learned occupancy-dependent change.
                self._occ_builder.reset();self._occ_models.reset()
                if self._occ_event_features:self._occ_event_features.reset();self._occ_event.reset()
        if pred is None:self._occ_unsupported_steps+=1
        lo,hi=super().targets(b,now,soon,people)
        floor,ceiling=b.comfort
        service=bool(self.ctx_now and not self.ctx_empty and not self.ctx_eod_off
                     and math.isfinite(people) and people>0.)
        threshold=float(OCCUPANCY_ARTIFACT['models'][self._occ_family]['native_intersection_threshold'])
        supported=pred is not None
        score=pred[2] if supported else np.full_like(lo,np.nan,dtype=float)
        enabled=bool(supported and service and OCCUPANCY_MODE=='veto')
        # The helper returns ordinary, inset occupied targets for rejected
        # inferred-vacant rooms, not the native widened proposal.
        applied_lo,applied_hi,inferred,accepted,retract=apply_occupancy_veto(
            lo,hi,b.comfort,r.sigma,self.base_margin,self.sigma_mult,score,threshold,enabled)
        valid_proposal=inferred&service
        self._occ_verification={
            'supported':supported,'enabled':enabled,'threshold':threshold,
            'native_low':np.asarray(lo).copy(),'native_high':np.asarray(hi).copy(),
            'native_proposed_vacant':valid_proposal.copy(),
            'verifier_accepted':(accepted&valid_proposal&supported).copy(),
            'applied_retracted':retract.copy(),'score':np.asarray(score).copy(),
            'applied_low':applied_lo.copy(),'applied_high':applied_hi.copy()}
        if np.any(retract):
            self._occ_veto_steps+=1;self._occ_veto_rooms+=int(retract.sum())
        return applied_lo,applied_hi
