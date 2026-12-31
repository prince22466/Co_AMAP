"""Small causal ARX room forecast and candidate projections.

Training target is a subsequently released public temperature sensor. No simulator
reward, evaluator temperatures, room occupancy labels or comparator actions.
"""
from __future__ import annotations
import math
import numpy as np
from physics import RHO_CP, tariffs, finite


def as_num(x):
    return float(x) if x is not None else np.nan


def profile_count(states, state, offset):
    """Same local clock, previously released weekday/weekend observations.
    A prediction for the building total, not a room count or proof of vacancy.
    """
    now=state["clock"]; h=now["hour_of_day"]; dow=now["weekday_monday_0"]
    if h is None or dow is None:
        return state["count"],0
    target=(int(round(h*12))+offset)%288
    day=(dow+(int(round(h*12))+offset)//288)%7
    samples=[]
    for s in states:
        # Only earlier dates (in simulated steps), and comparable day classes.
        if s["step"] > state["step"]-max(1,288-offset):
            continue
        clock=s["clock"]; h2=clock["hour_of_day"]; dow2=clock["weekday_monday_0"]
        if h2 is not None and dow2 is not None and (dow2<5)==(day<5) and int(round(h2*12))%288==target and np.isfinite(s["count"]):
            samples.append(s["count"])
    return (float(np.quantile(samples,.75)),len(samples)) if len(samples)>=2 else (state["count"],len(samples))


def context(building,state,offset):
    """Causal local-clock schedule projection. Holidays/DST not known in future."""
    h=state["clock"]["hour_of_day"]; dow=state["clock"]["weekday_monday_0"]
    if h is None or dow is None:
        return None
    h+=offset/12; dow=(dow+math.floor(h/24))%7; h=h%24
    b=building.c["building"]; a=b.get("morning_start_hour"); z=b.get("evening_start_hour")
    if a is None or z is None: return None
    return bool(dow<5 and a <= h+1e-6 < z)


class Adaptive:
    # Feature magnitudes normalized by a past-only per-room scaler.
    feature_names=("previous_delta_K","outside_minus_room_K","air_thermal_kW","reheat_proxy",
                   "slow_room_temperature_gap_K","building_count_per_room","building_count_change_per_room",
                   "comfort_schedule","hour_sine","hour_cosine")
    def __init__(self, building, packets):
        self.b=building
        self.states=[building.unpack(p) for p in packets]
        building.calibrate_limits(self.states,packets)
        self.flow=building.learn_flow(self.states)
        out=np.array([v["out"] for v in self.states[-145:]])
        changes=np.abs(np.diff(out,axis=0))
        self.weather_increment=np.array([float(np.quantile(col[np.isfinite(col)],.95)) if np.sum(np.isfinite(col))>=12 else np.nan for col in changes.T])
        self.slab=[]
        for s in self.states:
            t=s["temp"]; old=self.slab[-1] if self.slab else t
            # 2h half-life proxy for unresolved slow thermal mass; not measured slab T.
            alpha=1-2**(-1/24)
            self.slab.append(np.where(np.isfinite(t),np.where(np.isfinite(old),old+alpha*(t-old),t),np.nan))
        self.models=self.fit()
        self.delay=building.params["room_sensor_delay_steps"]
        self._event_cache={}
        self._count_cache={}

    def features(self,state,temp,previous,slow,prev_count):
        b=self.b; n=len(temp); out=np.full(n,np.nan); sat=np.full(n,np.nan); flow=b.zone_flows(state)
        mixed=b.mixed(state,temp)
        for i,g in enumerate(b.groups):
            out[g]=state["out"][i]
            sat[g]=min(mixed[i],state["sat"][i]) if finite([mixed[i],state["sat"][i]]) else np.nan
        air=np.where(flow==0,0.,RHO_CP*flow*(sat-temp)/1000)
        # Proxy, not an estimate of reheat kWh. Coefficient is learned from temperature.
        if state["hws_on"] == 0:
            heat=np.zeros(n)
        elif state["hws_on"] == 1 and np.isfinite(state["water_p"]) and state["water_p"]>=0:
            heat=np.where(flow==0,0.,state["valve"]*np.sqrt(state["water_p"])*np.maximum(0,state["tank"]-sat)*np.minimum(1,flow))
        else:
            heat=np.full(n,np.nan)
        h=state["clock"]["hour_of_day"]; theta=float(h)*np.pi/12 if h is not None else np.nan
        return np.column_stack((temp-previous,out-temp,air,heat,slow-temp,np.full(n,state["count"]/n),
            np.full(n,(state["count"]-prev_count)/n),np.full(n,state["mode"]),
            np.full(n,np.sin(theta)),np.full(n,np.cos(theta))))

    def _relative(self,x,previous):
        # First feature is last measured temperature increment; other features
        # are changes in forces/context since preceding action state.
        if previous is None:
            return np.full_like(x,np.nan)
        d=x-previous
        d[:,0]=x[:,0]
        return d

    def fit(self):
        delay=self.b.params["room_sensor_delay_steps"]
        xs=[];ys=[];ts=[];previous=None;last=None
        for k in range(1,len(self.states)-1):
            s=self.states[k]; next_s=self.states[k+1]; prev=self.states[k-1]
            eq=s if delay==1 else {**s, **{name:next_s[name] for name in ("damper","valve","qmax","p","q","sat","r","on","hws_on","tank","water_p")}}
            if s["step"] != prev["step"]+1 or next_s["step"]!=s["step"]+1:
                previous=None;last=None;continue
            now=self.features(eq,s["temp"],prev["temp"],self.slab[k],prev["count"])
            if last is not None and s["step"]==last+1:
                xs.append(self._relative(now,previous));ys.append(next_s["temp"]-s["temp"]);ts.append(s["step"])
            previous=now;last=s["step"]
        n=len(self.b.rooms)
        self.event_residuals=[]
        if not xs: return [None]*n
        x=np.array(xs); y=np.array(ys); t=np.array(ts)
        models=[]
        for r in range(n):
            good=np.isfinite(y[:,r]) & np.all(np.isfinite(x[:,r,:]),axis=1)
            xx=x[good,r,:]; yy=y[good,r]; tt=t[good]
            m=len(yy); cut=int(.6*m); validate=int(.8*m)
            if cut<40 or validate-cut<12 or m-validate<12:
                models.append(None); continue
            train,selection,cal=xx[:cut],xx[cut:validate],xx[validate:]
            scale=np.maximum(train.std(0),.02)
            z=train/scale
            weight=2.**(-(tt[cut-1]-tt[:cut])/576.)
            # Two regularization options; select using a separate earlier
            # chronological segment, not the trailing error-calibration segment.
            penalties=([1.]*10,[1.,5.,1.,1.,10.,500.,500.,1000.,1000.,1000.])
            fits=[]
            for penalty in penalties:
                coef=np.linalg.solve((z.T*weight)@z+np.diag(penalty), (z.T*weight)@yy[:cut])
                pred=(selection/scale)@coef
                fits.append((float(np.mean(np.abs(yy[cut:validate]-pred))),coef,penalty))
            _,coef,penalty=min(fits,key=lambda row:row[0])
            pred=(cal/scale)@coef
            err=yy[validate:]-pred
            width=max(.02,float(np.quantile(np.abs(err),.95)))
            mae=float(np.mean(np.abs(err)))
            persistence=float(np.mean(np.abs(yy[validate:])))
            trend=float(np.mean(np.abs(yy[validate:]-cal[:,0])))
            # An action-effect model that cannot beat a naive baseline is diagnostic
            # only. Do not waive this merely because it returns a numeric estimate.
            qualified=mae<=min(persistence,trend)+1e-8
            models.append({"scale":scale,"coef":coef,"width":width,
                          "bias":float(np.mean(err)),"qualified":qualified,"ridge_variant":("balanced" if penalty[5]==1. else "physical_shrinkage"),
                          "train_range_min":train.min(0),"train_range_max":train.max(0),
                          "samples":m,"training_samples":cut,"selection_samples":validate-cut,"calibration_samples":m-validate,
                          "calibration_mae_K":mae,"persistence_mae_K":persistence,"trend_mae_K":trend,
                          "calibration_p95_K":width})
        state_by_step={v["step"]:v for v in self.states}
        for k,step in enumerate(ts):
            increment=y[k]; err=np.full(n,np.nan)
            for i,m in enumerate(models):
                if m is not None and finite(x[k,i]):
                    err[i]=increment[i]-(x[k,i]/m["scale"])@m["coef"]
            self.event_residuals.append((int(step),state_by_step[step]["clock"],err))
        return models

    def event_prior(self,s):
        """Learn a recurring opening residual from completed, comparable clock
        transitions (never future labels). It is an observational prior, not
        an estimate of the causal effect of an alternative action.
        """
        h=s["clock"]["hour_of_day"];dow=s["clock"]["weekday_monday_0"]
        start=self.b.c["building"].get("morning_start_hour")
        if h is None or dow is None or start is None or dow>=5:
            return False,None,None,None
        # The window follows the supplied building schedule, not a city-specific time.
        offset_minutes=((h-start+12)%24-12)*60
        if not -30<=offset_minutes<=30:
            return False,None,None,None
        slot=int(round(h*12))%288
        if slot in self._event_cache:return self._event_cache[slot]
        old=[]
        for step,clock,err in self.event_residuals:
            hh=clock["hour_of_day"];dd=clock["weekday_monday_0"]
            if step<=self.states[-1]["step"]-240 and hh is not None and dd is not None and dd<5 and int(round(hh*12))%288==slot:
                old.append(err)
        n=len(self.b.rooms)
        shift=np.zeros(n);extra=np.zeros(n);samples=np.zeros(n,dtype=int)
        if old:
            data=np.array(old)
            for i in range(n):
                e=data[:,i];e=e[np.isfinite(e)];samples[i]=len(e)
                if len(e)>=2:
                    # Shrink toward the ordinary model when only a few past openings exist.
                    med=float(np.median(e));shift[i]=med*len(e)/(1+len(e))
                    extra[i]=float(np.max(np.abs(e-shift[i])))+.02
                elif len(e)==1:
                    extra[i]=float(abs(e[0]))+.1
        result=(True,shift,extra,samples)
        self._event_cache[slot]=result
        return result

    def predict(self,s,temp,previous,slow,prev_count,previous_features):
        raw=self.features(s,temp,previous,slow,prev_count)
        x=self._relative(raw,previous_features)
        next_t=np.full_like(temp,np.nan); uncertainty=np.full_like(temp,np.nan); support=np.zeros(len(temp),dtype=bool)
        during_opening,shift,extra,samples=self.event_prior(s)
        for i,m in enumerate(self.models):
            if m is None or not finite(x[i]):
                continue
            f=x[i]; z=f/m["scale"]
            excursion=np.maximum(m["train_range_min"]-f,f-m["train_range_max"])
            support[i]=bool(m["qualified"] and np.all(excursion <= .5*m["scale"]))
            next_t[i]=temp[i]+z@m["coef"]
            uncertainty[i]=m["width"]*(1+max(0.,float(np.max(excursion/m["scale"]))))*(1.0 if m["qualified"] else 2.0)
            if during_opening:
                next_t[i]+=shift[i]
                uncertainty[i]+=extra[i]
                support[i]=bool(support[i] and samples[i]>=2)
        return next_t,uncertainty,support,raw

    def diagnostics(self):
        return {"lag_steps":self.delay,"history_first_step":self.states[0]["step"],
                "history_last_step":self.states[-1]["step"],"learned_actuator_limits":self.b.limit_calibration,"weather_increment_p95_K":self.weather_increment,"flow_models":dict(zip(self.b.ahus,self.flow)),
                "thermal_models":{r:None if m is None else {k:m[k] for k in ("samples","training_samples","selection_samples","calibration_samples","calibration_mae_K","persistence_mae_K","trend_mae_K","calibration_p95_K","bias","qualified","ridge_variant")}
                                  for r,m in zip(self.b.rooms,self.models)}}

    def candidate(self, action, horizon):
        """Hold the proposed command for H intervals for comparison, never execute."""
        b=self.b; s=self.states[-1]; slow=self.slab[-1].copy(); temp=s["temp"].copy()
        prev=self.states[-2] if len(self.states)>1 else s
        prior_temp=prev["temp"].copy(); prev_count=prev["count"]
        cumulative_radius=np.zeros_like(temp); pending_support=np.ones(len(temp),bool)
        prev2=self.states[-3] if len(self.states)>2 else prev
        prev_features=self.features(prev,prev["temp"],prev2["temp"],self.slab[max(0,len(self.slab)-2)],prev2["count"]) if len(self.states)>2 else None
        if self.delay==1:
            # Pending action t-1 response is not yet visible in the room sensor.
            temp0, radius, pending_support, prev_features=self.predict(s,temp,prior_temp,slow,prev_count,prev_features)
            prior_temp,temp=temp,temp0
            cumulative_radius+=radius
            slow=slow+(1-2**(-1/24))*(temp-slow)
        else:
            prev_features=self.features(s,temp,prior_temp,slow,prev_count)
        equip,flow_diagnostics=b.project_equipment(s,action,self.flow)
        flow_supported=all(f["support"] for f in flow_diagnostics)
        flows_error=np.array([as_num(f["residual_m3_s"]) for f in flow_diagnostics])
        allsteps=[]; bad=False; cost=0.; carbon=0.; kwh=0.; lo_kwh=0.; hi_kwh=0.
        profile_prior=s["count"]; support=pending_support.copy(); bands=b.c["building"]
        comfort=bands.get("comfort_temp_window")
        for j in range(1,horizon+1):
            projected={**equip}
            clock=s["clock"]; h=clock["hour_of_day"]; dow=clock["weekday_monday_0"]
            if h is not None and dow is not None:
                h=h+(j-1+self.delay)/12
                projected["clock"]={"hour_of_day":h%24,"weekday_monday_0":(dow+math.floor(h/24))%7}
            offset=j-1+self.delay
            if offset not in self._count_cache:
                self._count_cache[offset]=profile_count(self.states,s,offset)
            count, samples=self._count_cache[offset]
            projected["count"]=count
            mode=context(b,s,j-1+self.delay)
            projected["mode"]=float(mode) if mode is not None else s["mode"]
            last_features=prev_features
            next_t,radius,good,prev_features=self.predict(projected,temp,prior_temp,slow,profile_prior,last_features)
            weather_radius=self.weather_increment*j
            low_weather={**projected,"q":np.maximum(0,projected["q"]-flows_error),"out":projected["out"]-weather_radius}
            high_weather={**projected,"q":projected["q"]+flows_error,"out":projected["out"]+weather_radius}
            # Paired stress projections for sensor-supported weather/flow uncertainty:
            # check both flow directions against both weather directions.
            errors=[]
            for q in (low_weather["q"],high_weather["q"]):
                for out in (low_weather["out"],high_weather["out"]):
                    val,_,_,_=self.predict({**projected,"q":q,"out":out},temp,prior_temp,slow,profile_prior,last_features)
                    errors.append(np.abs(val-next_t))
            radius+=np.max(errors,axis=0)
            # Sum per-step error widths (conservative heuristic, no independence assumption).
            cumulative_radius+=radius
            support &= good
            # Estimate nominal and plausible bounds for AHU electricity, NOT gas/total score.
            # The official evaluator bills the interval beginning at the
            # post-action simulator timestamp (request k+j), not k+j-1.
            e=b.energy({**projected,"clock":s["clock"]},next_t,offset=j)
            below=low_weather
            above=high_weather
            el=b.energy(below,next_t-cumulative_radius)["ahu_electric_kWh"]
            eh=b.energy(above,next_t+cumulative_radius)["ahu_electric_kWh"]
            kwh+=e["ahu_electric_kWh"];lo_kwh+=el;hi_kwh+=eh
            cost+=as_num(e["estimated_ahu_cost_USD"]);carbon+=as_num(e["estimated_ahu_carbon_kg"])
            # Always check the comfort band during arrival/scheduled occupied windows.
            # No per-room occupancy is known; never waive protection solely due to zero headcount.
            scheduled=context(b,s,j)
            possible=bool(scheduled is not False or s["soon"]==1 or (not np.isfinite(count)) or count>0 or s["count"]>0)
            band=comfort if possible else bands.get("eco_temp_window")
            if band is None or not finite(band):
                lower=np.nan;upper=np.nan
            else:
                lower,upper=band
            cold=np.maximum(0,lower-(next_t-cumulative_radius))
            hot=np.maximum(0,(next_t+cumulative_radius)-upper)
            if not finite(cold+hot) or np.any(cold+hot>0):
                bad=True
            event_active,_,_,event_samples=self.event_prior(projected)
            allsteps.append({"minutes_ahead":j*5,"public_count_scenario":count,"prior_days_matching_clock":samples,
              "opening_residual_prior_active":event_active,"min_matching_opening_samples":int(np.min(event_samples)) if event_active else None,
              "possible_occupied":possible,"temperature_band_K":[lower,upper],
              "rooms":{r:{"center_K":float(next_t[i]),"lower_K":float(next_t[i]-cumulative_radius[i]),
                "upper_K":float(next_t[i]+cumulative_radius[i]),"cold_bound_excursion_K":float(cold[i]),
                "hot_bound_excursion_K":float(hot[i]),"historical_feature_support":bool(support[i])}
                 for i,r in enumerate(b.rooms)},"ahu_electric_kWh":e["ahu_electric_kWh"]})
            prior_temp,temp=temp,next_t
            slow=slow+(1-2**(-1/24))*(temp-slow)
            profile_prior=count
        # Plant unknown even when disabled; do NOT label candidate 'safe'/approve.
        plant_active=bool(equip["hws_on"]!=0 or s["hws_on"]!=0)
        if plant_active:
            limitation="Active or recently active HWS. Heat transfer, tank/gas and pump costs are not identified."
        else:
            limitation="Boiler/pump/tank contribution not reconstructed; AHU-only comparison."
        return {"projection":"held command; current outdoor weather persisted; causal count scenario; advisory only",
          "flow_support":flow_supported,"thermal_feature_support_all_rooms":bool(np.all(support)),
          "band_violation_within_heuristic_intervals":bad,"all_room_band_risk_clear":bool(not bad and flow_supported and np.all(support) and not plant_active),
          "flow_diagnostics":flow_diagnostics,"horizon_steps":horizon,"ahus_projected_flow_m3_s":dict(zip(b.ahus,map(float,equip["q"]))),
          "predicted_ahu_electric_kWh":kwh,"heuristic_ahu_kWh_interval":[lo_kwh,hi_kwh],
          "predicted_ahu_cost_USD":cost,"predicted_ahu_carbon_kg":carbon,
          "whole_building_energy_known":False,"limitation":limitation,"trajectory":allsteps}
