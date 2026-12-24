"""Portable causal runtime capture for enriched tank prediction, SHADOW ONLY.

Bundler injects isolated namespace _TANK_FORECAST_NS of exact trained feature/
inference sources and byte-identical frozen research artifact. Native actor
and response subclasses capture pre-target causal feature rows; no global
monkeypatch, no simulator or future labels. V71 can roll back its actor;
only the final selected actor's own capture/returned native vector is read.
No qualified model means no actuation beyond unchanged published V71.
"""

class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    """The native response update is unchanged; retain its causal frame."""
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        frame=None
        try:
            frame=_TANK_FORECAST_NS['capture_predict_inputs'](self,skip_adapt)
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError):
            pass
        result=super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        self._tank_causal_prediction=None
        if frame is not None:
            try:
                self._tank_causal_prediction=_TANK_FORECAST_NS['finish_prediction'](frame,result,len(self.gain))
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError):
                self._tank_causal_prediction=None
        return result

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Capture the same pre-target snapshot used in exact FIT collection."""
    def apply(self,baseline,obs,nominal):
        self._tank_causal_frame=None
        self._tank_native_action=None
        # The actor receives the original native virtual-tank lane; only
        # public physical obs is passed later to predictor. No inferred truth.
        self._tank_decision_obs=obs
        try:
            native=super().apply(baseline,obs,nominal)
            self._tank_native_action={k:np.asarray(v).copy() for k,v in native.items()} if isinstance(native,dict) else None
            return native
        finally:
            self._tank_decision_obs=None

    def targets(self,baseline,now,soon,people):
        frame=None
        try:
            prediction=self.response._tank_causal_prediction
            if prediction is not None and self._tank_decision_obs is not None:
                key=id(baseline)
                if getattr(self,'_tank_mapping_key',None)!=key:
                    # Native _room_areas also updates wall caches. The
                    # training-time passive mapping supplies only area/order;
                    # preserve the actual actor geometry at capture.
                    old_exposure=self.wall_exposure
                    old_shared=self.shared_walls
                    try:
                        self._tank_static_mapping=_TANK_FORECAST_NS['static_actor_mapping'](self,baseline)
                    finally:
                        self.wall_exposure=old_exposure
                        self.shared_walls=old_shared
                    self._tank_mapping_key=key
                # These three fields are populated by final selected predictor
                # from *actual physical* gateway tank and issued history:
                # measured tank, prior count difference, action history.
                X,G=_TANK_FORECAST_NS['features_from_actor'](self,baseline,self._tank_decision_obs,
                    now,soon,people,prediction,math.nan,[],self._tank_static_mapping)
                frame=(X.copy(),G.copy())
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,AssertionError):
            frame=None
        low,high=super().targets(baseline,now,soon,people)
        if frame is not None:
            X,G=frame
            self._tank_causal_frame=(X,G,np.asarray(low,dtype=float).copy(),np.asarray(high,dtype=float).copy())
        else:
            self._tank_causal_frame=None
        return low,high


class FrozenTankShadowPredictor:
    """One scenario's causal history and unqualified research inference.

    Actor-side snapshots are pure copies and included in actor rollback.
    Predict is a nonmutating peek; commit is executed exactly once after
    final V71 dispatch, with only previous actual issued actions. No
    truth or future action, room identity, runtime label, or simulator API.
    """
    def __init__(self):
        ns=_TANK_FORECAST_NS
        self.ns=ns
        # Only the point native-request timing forecast survived FIT.
        # The delivered-heat auxiliary failed and no utility/risk labels
        # qualify; never evaluate or expose these as runtime estimates.
        self.model=ns['TankForecastDiagnostic']({
            **_TANK_FORECAST_ARTIFACT,'delivered_heat_model':None,'requested_flow_model':None,
        })
        self.state=ns['EnrichedTankFeatures'](ns['ROOM_FEATURES'],ns['GLOBAL_FEATURES'])
        self.previous_count=math.nan
        self.last_feature=None
        self.last_forecast=None
        self.last_native_action=None
        self.commit_calls=0
        self.valid_frame_calls=0
        self.native_idle_predictions=0
        self.invalid_frame_calls=0
        self.prediction_errors=0

    def reset(self):
        self.state.reset()
        self.previous_count=math.nan
        self.last_feature=None;self.last_forecast=None;self.last_native_action=None

    def _frame(self,b,obs,actor,prior,storage,native=None):
        frame=getattr(actor,'_tank_causal_frame',None);action=getattr(actor,'_tank_native_action',None)
        if frame is None or action is None:return None
        if native is not None:
            if set(action)!=set(native) or any(np.asarray(action[k]).tobytes()!=np.asarray(native[k]).tobytes() for k in native):
                return None
        X,G,low,high=frame
        X=X.copy();G=G.copy()
        physical=float(b._value(obs,b.fields.get('hws_supply_water_temperature_sensor')))
        rc_now=float(b._value(obs,b.fields.get('comfort_mode_now')))
        rc_soon=float(b._value(obs,b.fields.get('comfort_mode_soon')))
        if not (math.isfinite(physical) and 310.<=physical<=350. and rc_now in (0.,1.) and rc_soon in (0.,1.)):
            return None
        # Exact original feature extraction, with the three substitutions
        # deliberately delayed to only this selected final physical frame.
        G[6]=np.float32(physical)
        G[1]=np.float32(float(G[0])-self.previous_count)
        G[16]=np.float32(len(prior))
        hist=[(v['continuous_action'],v['discrete_action']) for v in prior]
        for lag,offset in ((1,25),(2,34)):
            encoded=np.stack(self.ns['previous_commands'](b,hist,lag),axis=-1).astype(np.float32)
            if encoded.shape!=(len(X),9):return None
            X[:,offset:offset+9]=encoded
        ref=storage.reference;actual=storage.actual
        if ref is None or actual is None or not all(map(math.isfinite,(ref,actual))):return None
        if abs(actual-physical)>2.*float(np.spacing(np.float32(350.))):return None
        rates=storage.rates
        rise,fall=(math.nan,math.nan) if rates is None else rates
        valves=[z['valve'] for u in b.ahus for z in u['zones']]
        if len(valves)!=len(X):return None
        kwargs=dict(native_continuous=action['continuous_action'],native_discrete=action['discrete_action'],
                    water_run_index=b.water_run,water_target_index=b.water_supply,water_pressure_index=b.water_pressure,
                    valve_indices=valves,low_K=low,high_K=high,reference_K=ref,storage_gap_K=max(0.,actual-ref),
                    supported_rise_K_tick=rise,supported_fall_K_tick=fall,public_morning=b.morning,public_evening=b.evening)
        return X,G,np.asarray([rc_now,rc_soon],dtype=np.float32),len(b.ahus),kwargs,action

    def predict(self,b,obs,actor,native,prior,storage):
        # Explicitly unqualified artifact. No speculative computation,
        # state mutation or admission probability gate. The one independent
        # diagnostic prediction runs after final native selection only.
        return TankAdmissionForecast(False,0.,0.,288)

    def commit(self,b,obs,actor,prior,storage):
        self.commit_calls+=1
        self.last_forecast=None;self.last_feature=None;self.last_native_action=None
        fr=self._frame(b,obs,actor,prior,storage)
        if fr is None:
            self.invalid_frame_calls+=1;self.reset();return False
        X,G,raw,ahu,kw,a=fr
        f=self.state.step(X,G,raw,ahu,**kw)
        self.previous_count=float(G[0]) if math.isfinite(float(G[0])) else math.nan
        if f is None:
            self.invalid_frame_calls+=1;return False
        self.valid_frame_calls+=1;self.last_feature=f.copy()
        self.last_native_action={k:v.copy() for k,v in a.items()}
        active=(bool(a['discrete_action'][b.water_run]) and
                bool(np.any(_v71_decode_flow(a['continuous_action'],b.water_pressure,kw['valve_indices'])>0.)))
        if not active:
            try:
                self.last_forecast=self.model.predict(f)
                self.native_idle_predictions+=1
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):
                self.prediction_errors+=1;self.last_forecast=None
        return True

    def report(self):
        return dict(qualified_for_control=False,prediction_only=True,
                    artifact_sha256=_TANK_PREDICTOR_ARTIFACT_SHA256,
                    calibrated_for_prediction=bool(_TANK_FORECAST_ARTIFACT.get('calibration')),
                    delivered_heat_forecast_enabled=False,utility_risk_forecast_enabled=False,
                    commit_calls=self.commit_calls,valid_frame_calls=self.valid_frame_calls,
                    native_idle_predictions=self.native_idle_predictions,
                    invalid_frame_calls=self.invalid_frame_calls,prediction_errors=self.prediction_errors)

def _TANK_LEARNED_FACTORY():
    return FrozenTankShadowPredictor()

_TANK_LEARNED_MODE='admission-only'
