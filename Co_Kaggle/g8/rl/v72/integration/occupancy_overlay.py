# V72 extension appended to the exact V71 notebook after replacing its direct
# occupancy call site. V71 plant/storage/dispatch remains upstream of final legal action.
# Builder embeds exact feature source, projection, backend, and frozen artifact.

class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        contract=capture_predict_inputs(self,skip_adapt)
        result=super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        self._v72_predict_contract=finish_prediction(contract,result,len(self.gain))
        return result


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """V72: replace individual-room occupancy inference with a shared causal learned model.

    Measured building headcount is a factual gateway input; model outputs uncertain
    room probabilities/count estimates. No native room departure predictor is
    consulted. Physical dispatch, comfort fence, and V71 storage shell remain.
    Building-level closure/recovery logic remains native in this version; positive
    public count always overrides an inferred closure. Opening probability, if the
    model has a separately trained head, is a recorded diagnostic only.
    """
    def __init__(self,parent,**kwargs):
        if kwargs.get('adaptive_occ',True) is False:
            raise ValueError('V72 does not permit the legacy per-room departure inference ablation')
        super().__init__(parent,**kwargs)

    def _v72_reset_inference(self):
        if getattr(self,'_v72_model',None) is None:
            self._v72_model=V72Backend(V72_ARTIFACT)
        else:
            self._v72_model.reset()
        self._v72_history=[]
        self._v72_prev_people=math.nan
        self._v72_last_tick=None
        self._v72_mapping=None
        self._v72_mapping_owner=None
        self._v72_ready=False
        self._v72_prediction=None
        self._v72_room_valid=None
        self._v72_called=False
        self._v72_last=None

    def reset(self):
        super().reset()
        self._v72_reset_inference()

    def _v72_tick(self,b,obs):
        hod,dow=self._decode_time(b,obs)
        if dow is None or not math.isfinite(hod):return None
        t=12.*hod;n=round(t)
        # The public clock is on the documented five-minute action grid. A gap
        # cannot support causal command/sensor alignment; do not interpolate.
        if abs(t-n)>1.e-3:return None
        return int(dow)*288+int(n)%288

    def apply(self,b,obs,nominal):
        tick=self._v72_tick(b,obs)
        continuous=(tick is not None and self._v72_last_tick is not None
                    and (tick-self._v72_last_tick)%(7*288)==1 and self.baseline is b)
        if not continuous:
            self._v72_reset_inference()
        # Native V68 response carries two preceding command slots. Before they
        # are aligned on a contiguous clock, abstain from vacancy widening.
        self._v72_ready=bool(continuous and len(self._v72_history)==2)
        # V71 may substitute a counterfactual tank in native planning. The
        # model's measured environmental inputs must remain the real gateway
        # readings captured by the outer final TransferPolicy.
        self._v72_observation=getattr(self,'_v72_gateway_observation',None)
        if self._v72_observation is None:
            self._v72_observation=obs
        self._v72_call_tick=tick
        self._v72_prediction=None;self._v72_room_valid=None
        self._v72_called=False;self._v72_last=None
        result=super().apply(b,obs,nominal)
        # Do not record `result` here: TransferPolicy below records the actual
        # selected legal action after the V71 storage shell.
        return result

    def _closure_hours(self,baseline,dow,hod,now,soon,people,rooms):
        hours=super()._closure_hours(baseline,dow,hod,now,soon,people,rooms)
        if math.isfinite(people) and people>0.:
            # Positive *measured* aggregate is evidence of occupancy. Native
            # calendar or inferred holiday must not suppress all-room service.
            self.holiday_mode=False
            self._holiday_day=None
            self.holiday_probability=0.
            self.hold_arrival_standby=False
            if not now:self._unscheduled_arrival=True
            return None
        return hours

    def targets(self,b,now,soon,people):
        self._v72_prediction=None
        self._v72_room_valid=None
        self._v72_called=True
        r=self.response
        contract=getattr(r,'_v72_predict_contract',None)
        if contract is not None:
            try:
                if self._v72_mapping_owner is not b:
                    self._v72_mapping=static_actor_mapping(self,b)
                    self._v72_mapping_owner=b
                # This exact boundary is BEFORE base targets advance day_steps,
                # peak_people or native occupancy state, as in the fitted corpus.
                X,G=features_from_actor(self,b,self._v72_observation,now,soon,people,
                                        contract,self._v72_prev_people,self._v72_history,self._v72_mapping)
                fields={k:i for i,k in enumerate(ROOM_FEATURES)}
                critical=[fields[k] for k in ('measured_K','delta_measured_K','innovation_kW',
                          'gain_K_per_kW','prediction_sigma_K','current_pred_K','idle_pred_K','outdoor_K')]
                self._v72_room_valid=np.isfinite(X[:,critical]).all(axis=1)
                raw_schedule=(b._value(self._v72_observation,b.fields.get('comfort_mode_now')),
                              b._value(self._v72_observation,b.fields.get('comfort_mode_soon')))
                self._v72_prediction=self._v72_model.step(X,G,raw_schedule=raw_schedule)
            except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
                # Unusable evidence loses only learned vacancy permission,
                # never causes a legacy vacancy inference or a hidden retry.
                self._v72_model.reset()
                self._v72_history=[];self._v72_prev_people=math.nan
                self._v72_ready=False
        low,high=super().targets(b,now,soon,people)
        if self._v72_last is not None:
            self._v72_last['applied_low']=np.asarray(low,dtype=float).copy()
            self._v72_last['applied_high']=np.asarray(high,dtype=float).copy()
        return low,high

    def _v72_predict_vacant(self,b,now,soon,people,empty,eod_off,n_z):
        # Called at the exact base V68 targets vacancy site; legacy per-room
        # predictor not executed, even before its old seven-hour daily gate.
        self.departures=None
        service=bool(now and not empty and not eod_off)
        valid=self._v72_room_valid
        if valid is None:valid=np.zeros(n_z,dtype=bool)
        pred=self._v72_prediction
        vacant,reason=project_v72_vacancies(pred,people,service,self._v72_ready,valid)
        if vacant.shape!=(n_z,):raise ValueError('V72 model room shape mismatch')
        # Diagnostics are causal model outputs only. No private truth is read by
        # this controller, and these values are never a substitute for evaluation.
        self._v72_last={'service':service,'headcount':float(people),'ready':bool(self._v72_ready),
                         'reason':reason,'learned_supported':bool(pred is not None and pred.get('supported',False)),
                         'vacant':vacant.copy(),'room_feature_valid':np.asarray(valid,bool).copy(),
                         'prediction':pred}
        return vacant

    def _v72_record_emitted(self,action):
        # Called ONLY by the final TransferPolicy after V71 hard transaction.
        if not self._v72_called or self._v72_call_tick is None:
            self._v72_reset_inference();return
        c=np.asarray(action['continuous_action'],dtype=np.float32)
        d=np.asarray(action['discrete_action'],dtype=np.int32)
        if c.ndim!=1 or d.ndim!=1 or not np.isfinite(c).all():
            self._v72_reset_inference();return
        self._v72_history.append((c.copy(),d.copy()))
        self._v72_history=self._v72_history[-2:]
        self._v72_prev_people=float(self.ctx_people) if math.isfinite(self.ctx_people) else math.nan
        self._v72_last_tick=self._v72_call_tick


class TransferPolicy(TransferPolicy):
    """V72 experimental learned room occupancy on the independently frozen V71."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.v72_diagnostics={'decisions':0,'learned_supported_steps':0,'learned_direct_steps':0,
                              'vacant_room_ticks':0,'vacancy_steps':0,'fallback_or_nonservice_steps':0,
                              'reason_counts':{}}
    def get_action(self,obs):
        # Mark the exact physical frame before the V71 transaction. If V71
        # deep-copies/rolls back the speculative actor, the raw frame and
        # predecision inference state are copied as well; only the selected
        # final actor is recorded below. Never record a stale previous call.
        initial=self.actor
        initial._v72_gateway_observation=obs
        initial._v72_called=False
        initial._v72_last=None
        try:
            action=super().get_action(obs)
        finally:
            self.actor._v72_gateway_observation=None
            initial._v72_gateway_observation=None
        diag=self.actor._v72_last
        d=self.v72_diagnostics;d['decisions']+=1
        reason=diag['reason'] if diag is not None else 'native_plant_fallback'
        d['reason_counts'][reason]=d['reason_counts'].get(reason,0)+1
        if diag is not None and diag['learned_supported']:d['learned_supported_steps']+=1
        if reason=='learned_direct':d['learned_direct_steps']+=1
        else:d['fallback_or_nonservice_steps']+=1
        if diag is not None:
            n=int(np.sum(diag['vacant']));d['vacant_room_ticks']+=n;d['vacancy_steps']+=int(n>0)
        self.actor._v72_record_emitted(action)
        return action
