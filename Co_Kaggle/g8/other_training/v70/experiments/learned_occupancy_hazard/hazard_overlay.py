"""Experimental native-conditioned learned hazard veto; no new vacancies."""
# The build script inserts HAZARD_ARTIFACT, HAZARD_MODE and shared feature code.
class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        contract=capture_predict_inputs(self,skip_adapt)
        value=super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        self._hazard_contract=finish_prediction(contract,value,len(self.gain))
        return value

def hazard_veto_projection(lo,hi,comfort,sigma,base_margin,sigma_mult,proposal,risk,threshold,enabled):
    """High-risk *native* proposal gets ordinary occupied band, never wider."""
    floor,ceil=comfort
    lo=np.asarray(lo);hi=np.asarray(hi);sig=np.asarray(sigma);score=np.asarray(risk,float)
    prop=np.asarray(proposal,bool)&(lo<floor-.5)&(hi>ceil+.5)
    valid=np.isfinite(score)&np.isfinite(sig)
    accepted=prop&valid&(score<=threshold)
    retract=prop&valid&~accepted if enabled else np.zeros_like(prop)
    margin=np.minimum(min(.10,(ceil-floor)/2),np.maximum(0.,base_margin+sigma_mult*sig))
    return np.where(retract,floor+margin,lo),np.where(retract,ceil-margin,hi),accepted,retract

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._hazard_feat=HazardFeatures(ROOM_FEATURES,GLOBAL_FEATURES)
        self._hazard_hist=[];self._hazard_prev_people=math.nan;self._hazard_tick=None
        self._hazard_verification=None;self._hazard_veto_calls=0;self._hazard_veto_rooms=0;self._hazard_supported_steps=0;self._hazard_unsupported_steps=0
        m=HAZARD_ARTIFACT['model']
        self._hazard_mean=np.asarray(m['mean'],float);self._hazard_std=np.asarray(m['std'],float)
        self._hazard_coef=np.asarray(m['coef'],float);self._hazard_intercept=float(m['intercept'])

    def apply(self,b,obs,nominal):
        hod,dow=self._decode_time(b,obs)
        tick=288*dow+round(12*hod)%288 if dow is not None and math.isfinite(hod) else None
        if self._hazard_tick is None or tick is None or (tick-self._hazard_tick)%(7*288)!=1 or self.baseline is not b:
            self._hazard_feat.reset();self._hazard_hist=[];self._hazard_prev_people=math.nan
        if getattr(self,'_hazard_mapping_owner',None) is not b:
            try:self._hazard_mapping=static_actor_mapping(self,b)
            except (ValueError,TypeError,KeyError,AttributeError,IndexError):self._hazard_mapping=None
            self._hazard_mapping_owner=b
        self._hazard_obs=obs
        result=super().apply(b,obs,nominal)
        self._hazard_tick=tick
        if self.response is not None:
            self._hazard_hist.append((np.asarray(result['continuous_action'],dtype=np.float32).copy(),np.asarray(result['discrete_action'],dtype=np.int32).copy()))
            self._hazard_hist=self._hazard_hist[-2:]
            self._hazard_prev_people=float(self.ctx_people) if math.isfinite(self.ctx_people) else math.nan
        return result

    def targets(self,b,now,soon,people):
        self._hazard_verification=None
        # Exact pre-native-target base extraction used in fit data.
        r=self.response;contract=getattr(r,'_hazard_contract',None);base=None
        if contract is not None and self._hazard_mapping is not None:
            try:base=features_from_actor(self,b,self._hazard_obs,now,soon,people,contract,self._hazard_prev_people,self._hazard_hist,self._hazard_mapping)
            except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):base=None
        lo,hi=super().targets(b,now,soon,people)
        floor,ceil=b.comfort;service=bool(self.ctx_now and not self.ctx_empty and not self.ctx_eod_off and math.isfinite(people) and people>0.)
        prop=(np.asarray(lo)<floor-.5)&(np.asarray(hi)>ceil+.5)&service
        score=np.full(len(lo),np.nan);prob=np.full(len(lo),np.nan);supported=False
        if base is not None:
            try:
                X,G=base;dep=self.departures;n=len(lo)
                cnt=np.zeros(n) if dep is None else np.asarray(dep.counts,float)
                conf=np.full(n,np.nan) if dep is None else np.asarray(dep.confidence_err,float)
                feat,_=self._hazard_feat.one(X,G,prop,cnt,conf)
                score=np.clip((feat-self._hazard_mean)/self._hazard_std,-8.,8.)@self._hazard_coef+self._hazard_intercept
                c=HAZARD_ARTIFACT['calibration']['hazard']['platt']
                z=np.clip((score-c['mean'])/c['scale'],-20.,20.)*c['a']+c['b']
                prob=1./(1.+np.exp(-np.clip(z,-80.,80.)))
                supported=bool(np.isfinite(score).all() and np.isfinite(people) and people>=0)
            except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
                self._hazard_feat.reset()
        if supported:self._hazard_supported_steps+=1
        else:self._hazard_unsupported_steps+=1
        threshold=float(HAZARD_ARTIFACT['calibration']['hazard']['score_thresholds']['0.9'])
        enabled=bool(supported and service and HAZARD_MODE=='veto')
        applied_lo,applied_hi,accepted,retracted=hazard_veto_projection(lo,hi,b.comfort,r.sigma,self.base_margin,self.sigma_mult,prop,score,threshold,enabled)
        self._hazard_verification={'supported':supported,'enabled':enabled,'threshold':threshold,
            'native_proposed_vacant':prop.copy(),'native_low':np.asarray(lo).copy(),'native_high':np.asarray(hi).copy(),
            'risk_score':score.copy(),'risk_probability':prob.copy(),'verifier_accepted':accepted.copy(),
            'applied_retracted':retracted.copy(),'applied_low':applied_lo.copy(),'applied_high':applied_hi.copy()}
        if np.any(retracted):self._hazard_veto_calls+=1;self._hazard_veto_rooms+=int(retracted.sum())
        return applied_lo,applied_hi
