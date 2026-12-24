"""Small deployment-safe causal feature transform for next *policy* heat request.
No simulator, reward, occupancy truth, or building/weather ID dependencies.
The caller supplies public observation + causal response/last emitted command
snapshot using the exact frozen V72 43/18 extraction schema. The learner uses
no native vacancy or derived holiday/cap feature. Reset on broken 5-minute
clock/geometry or invalid public observations.
"""
import math
from collections import deque
import numpy as np

# Reproduce the pinned e119 actor's native public tariff/context table,
# not a learned or city-specific schedule. Electricity USD/kWh, grid kg/kWh.
WEEKDAY_PRICE=np.asarray([16]*6+[18]*6+[20]*7+[16]*5,dtype=float)/100.
WEEKEND_PRICE=np.full(24,.16)
GRID_CARBON=np.asarray([88.1967,87.7919,87.8761,87.8305,88.0028,88.1965,
89.7066,93.9795,98.8587,100.7854,101.3867,101.7796,102.5919,103.4404,
104.1380,104.7359,102.0714,97.0423,93.5790,92.4636,91.7291,90.6921,
89.7655,88.9995],dtype=float)/1000.
EPS=2.*float(np.spacing(np.float32(350.)))
WINDOWS=(3,12,48,144,288)
HORIZONS=(1,3,6,12,24,48,96,144,288)
ROOM_STATS=('temperature_minus_comfort_low','idle_minus_comfort_low','current_pred_minus_comfort_low','delta_measured_K','prediction_sigma_K','gain_K_per_kW','thermal_memory','outdoor_K','innovation_kW','observed_net_kW','pending_net_kW')
CLOCK_FEATURES=('hod_sin','hod_cos','dow_sin','dow_cos','weekend','raw_schedule_now','raw_schedule_soon','public_headcount_per_room','public_headcount_delta_per_room','electricity_USD_kWh','grid_kg_kWh','outdoor_min_K','outdoor_mean_K','outdoor_max_K')
BASE_NAMES=CLOCK_FEATURES+('room_count','ahu_count','public_area_cells_logsum','comfort_low_K','comfort_high_K','measured_tank_K','tank_delta_K','previous_actual_target_K','previous_actual_water_run','previous_actual_pressure_fraction','previous_actual_flow_sum','previous_actual_flow_mean','previous_actual_flow_max','previous_actual_positive_room_fraction','prior_command_available','log_prior_ticks','seen_prior_request','log_ticks_since_prior_request','log_contiguous_empty_ticks','causal_rise_K_tick','causal_fall_K_tick','causal_full_step_rates_supported')
STAT_NAMES=tuple(f'{v}_{k}' for v in ROOM_STATS for k in ('min','mean','max'))
HISTORY_NAMES=tuple(f'{v}_{n}' for n in WINDOWS for v in ('past_active_fraction','past_requested_flow_mean','past_tank_mean_K','past_outdoor_mean_K','past_coldest_margin_mean_K','past_history_available_fraction'))
FEATURE_NAMES=BASE_NAMES+STAT_NAMES+HISTORY_NAMES
CLOCK_ONLY_NAMES=CLOCK_FEATURES

def decode_issued_snapshot(X,room_index,lag=1):
    """Actual prior issued action reconstructed from recorded normalized f32 slots.
    Positive flow is water_run AND valve × sqrt(shared pressure fraction).
    Returns no estimate on missing/inconsistent shared inputs. No truth fields.
    """
    r=np.asarray(X,float);i=room_index;prefix=f'previous{lag}_'
    vals={k:r[:,i[prefix+k+'_cmd']] for k in ('water_temp','water_pressure','valve')}
    run=r[:,i[prefix+'water_run']]
    if not all(np.isfinite(v).all() for v in (*vals.values(),run)):
        return None
    if not (np.all((run==0)|(run==1)) and np.all(run==run[0]) and
            np.all(vals['water_temp']==vals['water_temp'][0]) and np.all(vals['water_pressure']==vals['water_pressure'][0])):
        return None
    if any((np.abs(v)>1.).any() for v in vals.values()):
        return None
    water=bool(run[0]);pressure=float(np.float32((np.float32(vals['water_pressure'][0])+1.)*10.))/20.
    target=float(np.float32(310.+(np.float32(vals['water_temp'][0])+1.)*20.))
    valve=np.asarray((r[:,i[prefix+'valve_cmd']].astype(np.float32)+1.)*.5,np.float32).astype(float)
    flow=np.sqrt(pressure)*valve*float(water)
    return dict(active=bool(np.any(flow>0.)),flow=flow,flow_sum=float(flow.sum()),flow_mean=float(flow.mean()),flow_max=float(flow.max()),positive_fraction=float((flow>0.).mean()),target_K=target,water_run=water,pressure_fraction=pressure)

def _stats(x):
    return [float(np.min(x)),float(np.mean(x)),float(np.max(x))]

def _supported_rates(up,down):
    def get(x):
        return float(np.median(x)) if len(x)>=3 and min(x)>EPS and max(x)<=5. and max(x)-min(x)<=4.*EPS else math.nan
    a,b=get(up),get(down)
    return a,b,bool(math.isfinite(a) and math.isfinite(b))

class CausalTankFeatures:
    """One sequential state per episode. step() returns features before model/action.
    The actual native idle state at current decision is a separate caller gate.
    """
    def __init__(self,room_names,global_names):
        self.r={k:i for i,k in enumerate(room_names)}
        self.g={k:i for i,k in enumerate(global_names)}
        if not len(self.r)==43 or not len(self.g)==18:
            raise ValueError('unexpected causal feature schema')
        self.reset()
    def reset(self):
        self.history=deque(maxlen=max(WINDOWS));self.rise=deque(maxlen=8);self.fall=deque(maxlen=8)
        self.last_clock=None;self.last_R=None;self.last_tank=None
        self.ticks=0;self.empty_ticks=0;self.since_active=0;self.seen_active=False
    def step(self,X,G,raw_schedule,ahu_count,*,reset=False):
        X=np.asarray(X,float);G=np.asarray(G,float);R=len(X);r,g=self.r,self.g
        if reset:self.reset()
        if X.shape!=(R,43) or G.shape!=(18,) or R<1 or int(ahu_count)<1:
            self.reset();return None
        hour=float(G[g['clock_hour']]);weekday=float(G[g['weekday']]);tank=float(G[g['measured_tank_K']]);num=float(G[g['headcount_gateway']])
        lo=float(G[g['comfort_low_K']]);hi=float(G[g['comfort_high_K']])
        schedule=np.asarray(raw_schedule,float)
        if not (all(math.isfinite(v) for v in (hour,weekday,tank,num,lo,hi)) and 0<=hour<24.001 and 0<=weekday<=6 and weekday==round(weekday) and
                310.<=tank<=350. and num>=0 and num==round(num) and hi>lo and schedule.shape==(2,) and np.all((schedule==0)|(schedule==1))):
            self.reset();return None
        tick=(int(round(12*hour))%288)+int(weekday)*288
        if abs(12*hour-round(12*hour))>1.e-3:
            self.reset();return None
        if self.last_R is not None and (R!=self.last_R or (tick-self.last_clock)%(7*288)!=1):
            self.reset()
        T=X[:,r['measured_K']];out=X[:,r['outdoor_K']];area=X[:,r['area_cells']]
        # Critical live sensor/model fields; model may not invent missing rooms.
        vals=[T-lo,X[:,r['idle_pred_K']]-lo,X[:,r['current_pred_K']]-lo,
              X[:,r['delta_measured_K']],X[:,r['prediction_sigma_K']],X[:,r['gain_K_per_kW']],X[:,r['thermal_memory']],
              out,X[:,r['innovation_kW']],X[:,r['observed_net_kW']],X[:,r['pending_net_kW']]]
        # Innovation and prior-command-derived quantities can be absent at
        # reset. For other critical public/causal features require support.
        if not (np.isfinite(T).all() and np.isfinite(out).all() and np.isfinite(area).all() and (area>0).all() and all(np.isfinite(v).all() for v in vals[:8])):
            self.reset();return None
        prior=decode_issued_snapshot(X,r,1)
        if self.last_clock is None:
            # Unknown predecessor after reset must not be used, even if a stale
            # actor supplied previous slots. Cold start intentionally abstains
            # from historical flow interpretation, but current features remain.
            prior=None
        delta=tank-self.last_tank if self.last_tank is not None else math.nan
        if prior is not None and math.isfinite(delta):
            req=prior['target_K']-self.last_tank
            if delta*req>0. and abs(delta)>EPS and abs(req)-abs(delta)>EPS and abs(delta)<=5.:
                (self.rise if delta>0. else self.fall).append(abs(delta))
        rise,fall,rate_ok=_supported_rates(self.rise,self.fall)
        if prior is not None:
            if prior['active']:
                self.seen_active=True;self.since_active=0
            else:self.since_active+=1
        self.empty_ticks=self.empty_ticks+1 if num==0 else 0
        # Past request/raw thermal values indexed by current observation, prior
        # action slot only. The history windows do not see action t.
        self.history.append((float(prior['active']) if prior else math.nan,prior['flow_sum'] if prior else math.nan,tank,float(out.mean()),float((T-lo).min())))
        self.ticks+=1
        # Public time/published tariff only; no future weather, native holiday
        # estimate, scenario identity, or per-room occupancy.
        wh=int(hour)%24;weekday_flag=int(weekday)<5
        raw_delta=G[g['headcount_delta']]
        f=[math.sin(2*math.pi*hour/24),math.cos(2*math.pi*hour/24),math.sin(2*math.pi*weekday/7),math.cos(2*math.pi*weekday/7),float(not weekday_flag),*schedule.tolist(),num/R,float(raw_delta)/R if self.last_clock is not None and math.isfinite(raw_delta) else math.nan,
           float((WEEKDAY_PRICE if weekday_flag else WEEKEND_PRICE)[wh]),float(GRID_CARBON[wh]),float(out.min()),float(out.mean()),float(out.max()),R,int(ahu_count),float(np.log1p(area.sum())),lo,hi,tank,delta,
           *( [prior['target_K'],float(prior['water_run']),prior['pressure_fraction'],prior['flow_sum'],prior['flow_mean'],prior['flow_max'],prior['positive_fraction']] if prior else [math.nan]*7),float(prior is not None),math.log1p(self.ticks-1),float(self.seen_active),math.log1p(self.since_active),math.log1p(self.empty_ticks),rise,fall,float(rate_ok)]
        for a in vals:
            q=a[np.isfinite(a)];f.extend(_stats(q) if len(q) else [math.nan]*3)
        h=np.asarray(self.history,float)
        for n in WINDOWS:
            hh=h[-n:]
            for j in range(5):
                q=hh[:,j];q=q[np.isfinite(q)]
                f.append(float(q.mean()) if len(q) else math.nan)
            f.append(float(len(hh))/n)
        self.last_clock=tick;self.last_tank=tank;self.last_R=R
        f=np.asarray(f,np.float32)
        assert f.shape==(len(FEATURE_NAMES),)
        return f
