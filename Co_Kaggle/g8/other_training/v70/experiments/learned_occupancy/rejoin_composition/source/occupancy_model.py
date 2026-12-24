"""Portable causal temporal occupancy count models (NumPy deployment only).

The simulator's per-room counts are training labels, never observations.
A factorized categorical likelihood is conditioned on the public aggregate;
conditioning defines a coherent joint over counts when the sum is integral.
Neither room names nor case identity participates in any model feature.
"""
from collections import deque
import math
import numpy as np

LAGS=(1,2,3,6)
ROLL=(6,24)
HISTORY_ROOM_NAMES=(
    'measured_K','delta_measured_K','innovation_kW','innovation_centered_kW','stable',
    'prediction_sigma_K','current_pred_K','idle_pred_K','response_last_power_kW',
    'observed_net_kW','pending_net_kW','slab_gap_K','previous1_damper_cmd',
    'previous1_valve_cmd','previous1_ahu_run','previous1_ahu_sat_cmd','previous1_water_run')
RELATIVE_ROOM_NAMES=(
    'measured_K','delta_measured_K','innovation_kW','current_pred_K','idle_pred_K',
    'response_last_power_kW','observed_net_kW','pending_net_kW','slab_gap_K',
    'gain_K_per_kW','prediction_sigma_K')
# Raw sensor headcount magnitudes and day counters are normalized before use.
# Absolute simulation step number and raw gateway headcount encoding are
# excluded; they are not room occupancy evidence and can leak episode identity.
EXCLUDED_GLOBAL={'prior_action_count','thermal_steps','headcount_raw','num_rooms'}
PER_ROOM_GLOBAL={'headcount_gateway','headcount_delta','observed_peak_people'}
SCHEDULE_GLOBAL={'headcount_gateway','headcount_delta','schedule_now','schedule_soon','clock_hour','weekday',
                 'inferred_room_cap','observed_peak_people','day_steps','hours_until_next_occupancy'}

def _selected(names,wanted):
    return [names.index(k) for k in wanted if k in names]

def finite(x,valid):
    x=np.asarray(x,float);valid=np.asarray(valid,bool)&np.isfinite(x)
    return np.where(valid,x,0.),valid

class CausalFeatures:
    """Shared offline/online causal transformation; reset on gaps/new building."""
    def __init__(self,room_names,global_names):
        self.room_features=list(room_names);self.global_features=list(global_names)
        self.hidx=_selected(self.room_features,HISTORY_ROOM_NAMES)
        self.ridx=_selected(self.room_features,RELATIVE_ROOM_NAMES)
        self.gidx=[i for i,k in enumerate(self.global_features) if k not in EXCLUDED_GLOBAL]
        self.sidx=[i for i,k in enumerate(self.global_features) if k in SCHEDULE_GLOBAL]
        self.h=deque(maxlen=max(ROLL));self.g=deque(maxlen=max(LAGS));self.s=deque(maxlen=max(LAGS))
        self.n=None
    def reset(self):
        self.h.clear();self.g.clear();self.s.clear();self.n=None
    def one(self,x,x_valid,g,g_valid,*,reset=False):
        x,xv=finite(x,x_valid);g,gv=finite(g,g_valid)
        if x.ndim!=2 or x.shape[1]!=len(self.room_features) or g.shape!=(len(self.global_features),):
            raise ValueError('feature schema/shape mismatch')
        n=x.shape[0]
        if n<1:raise ValueError('no rooms')
        if reset or self.n!=n:self.reset()
        self.n=n;g=g.copy()
        for i,k in enumerate(self.global_features):
            if k in PER_ROOM_GLOBAL:g[i]/=n
            elif k=='day_steps':g[i]/=288.
        if 'clock_hour' in self.global_features:
            i=self.global_features.index('clock_hour');phase=2.*np.pi*g[i]/24.
            clock=np.array([np.sin(phase),np.cos(phase)])*float(gv[i])
        else:clock=np.zeros(2)
        gx=np.concatenate([g[self.gidx],gv[self.gidx].astype(float),clock])
        sx=np.concatenate([g[self.sidx],gv[self.sidx].astype(float),clock])
        xx=x[:,self.hidx];xm=xv[:,self.hidx].astype(float)
        # Relative features factor out common outdoor/plant/clock drift. Median
        # only among rooms with valid causal observations at this same tick.
        rel=[]
        for i in self.ridx:
            ok=xv[:,i];mid=np.median(x[ok,i]) if ok.any() else 0.
            rel.append(np.where(ok,x[:,i]-mid,0.))
        relative=np.column_stack(rel) if rel else np.empty((n,0))
        # History values are strictly preceding calls; missing/gap first
        # samples use current valid readings instead of fabricated future data.
        past=list(self.h);gpast=list(self.g);spast=list(self.s)
        lag=[];glag=[];slag=[]
        for l in LAGS:
            old,old_valid=past[-min(l,len(past))] if past else (xx,xm)
            lag.extend([np.where((old_valid>0.)&(xm>0.),xx-old,0.),old_valid*xm])
            oldg=gpast[-min(l,len(gpast))] if gpast else gx
            glag.append(gx-oldg)
            olds=spast[-min(l,len(spast))] if spast else sx;slag.append(sx-olds)
        rolls=[]
        for k in ROLL:
            z=past[-(k-1):]+[(xx,xm)]
            a=np.stack([q[0] for q in z]);m=np.stack([q[1] for q in z])
            cnt=m.sum(axis=0);mu=np.sum(a*m,axis=0)/np.maximum(cnt,1.)
            var=np.sum(m*(a-mu)**2,axis=0)/np.maximum(cnt,1.)
            rolls.extend([mu,np.sqrt(np.maximum(var,0.)),cnt/float(k)])
        glob=np.concatenate([gx,*glag]);sched=np.concatenate([sx,*slag])
        broad=np.broadcast_to(glob[None,:],(n,len(glob)));schedule_broad=np.broadcast_to(sched[None,:],(n,len(sched)))
        feat=np.concatenate([x,xv.astype(float),relative,*lag,*rolls,broad],axis=1)
        self.h.append((xx.copy(),xm.copy()));self.g.append(gx.copy());self.s.append(sx.copy())
        return feat.astype(np.float32),schedule_broad.astype(np.float32)

def softmax(z):
    z=np.asarray(z,float);z=z-np.max(z,axis=-1,keepdims=True)
    p=np.exp(z);return p/np.maximum(np.sum(p,axis=-1,keepdims=True),1e-300)

def normalized(p):
    p=np.maximum(np.asarray(p,float),1e-12)
    return p/np.maximum(p.sum(axis=-1,keepdims=True),1e-300)

def condition_counts(p,total):
    """Return exact count marginals under independent-room prior conditioned on sum.
    
    Exponential tilting keeps the target sum near the mass center; tilting is
    invariant once conditioned on that same sum. Prefix/suffix convolution
    computes all room marginals without enumerating exponentially many states.
    For nonintegral/unsupported totals, return None; do not make a false exact claim.
    """
    raw=np.asarray(p,float)
    if raw.ndim!=2 or raw.shape[0]<1 or raw.shape[1]<2 or not np.isfinite(raw).all() or np.any(raw<0):
        return None
    R,Q=raw.shape;K=Q-1
    if not math.isfinite(float(total)):return None
    N=int(round(float(total)))
    if abs(float(total)-N)>1e-5 or N<0 or N>R*K:return None
    if N==0:
        q=np.zeros_like(raw);q[:,0]=1.;return q
    if N==R*K:
        q=np.zeros_like(raw);q[:,K]=1.;return q
    base=normalized(raw);logp=np.log(base);k=np.arange(Q,dtype=float)
    a,b=-50.,50.
    for _ in range(32):
        m=(a+b)/2.;tilted=softmax(logp+m*k)
        if np.sum(tilted@k)<N:a=m
        else:b=m
    tilted=softmax(logp+((a+b)/2.)*k)
    pre=np.zeros((R+1,N+1));post=np.zeros_like(pre);pre[0,0]=post[R,0]=1.
    for i in range(R):
        v=np.convolve(pre[i],tilted[i])[:N+1];pre[i+1]=v/max(v.sum(),1e-300)
        j=R-1-i;v=np.convolve(post[j+1],tilted[j])[:N+1];post[j]=v/max(v.sum(),1e-300)
    out=np.zeros_like(raw)
    for i in range(R):
        for j in range(min(K,N)+1):
            t=N-j
            out[i,j]=tilted[i,j]*np.dot(pre[i,:t+1],post[i+1,t::-1])
    s=out.sum(axis=1,keepdims=True)
    if np.any(s<=0) or not np.isfinite(s).all():return None
    out/=s
    if abs(float(np.sum(out@k))-N)>1e-7*max(1,N):
        raise ArithmeticError('aggregate conditioning invariant failed')
    return out

class CountEstimator:
    """Learned temporal classification + validation-calibrated transition prior."""
    def __init__(self,artifact):
        self.art=artifact;self.net=artifact['network'];self.classes=np.asarray(artifact['network']['classes'],int)
        self.T=float(artifact['temperature']);self.mix=float(artifact['transition_mix'])
        self.trans=np.asarray(artifact['transition'],float)
        self.prev=None;self.prev_total=None
        self.mean=np.asarray(self.net['mean'],float);self.scale=np.asarray(self.net['scale'],float)
        self.W=[np.asarray(x,float) for x in self.net['weights']]
        self.B=[np.asarray(x,float) for x in self.net['biases']]
        self.K=self.trans.shape[-1]-1
    def reset(self):
        self.prev=None;self.prev_total=None
    def network_logits(self,x):
        z=np.clip((np.asarray(x,float)-self.mean)/np.maximum(self.scale,1e-8),-8.,8.)
        for W,b in zip(self.W[:-1],self.B[:-1]):z=np.maximum(0.,z@W+b)
        v=z@self.W[-1]+self.B[-1]
        if v.shape[1]==1 and len(self.classes)==2:v=np.column_stack([np.zeros(len(v)),v[:,0]])
        out=np.full((len(v),self.K+1),-35.,float);out[:,self.classes]=v
        return out
    def step_from_logits(self,logits,total,*,reset=False):
        if reset:self.reset()
        obs=softmax(np.asarray(logits,float)/max(self.T,1e-6));p=obs
        valid_total=math.isfinite(float(total)) and float(total)>=0.
        if (self.mix>0 and self.prev is not None and self.prev.shape==obs.shape
                and self.prev_total is not None and valid_total):
            d=float(total)-self.prev_total;direction=0 if d<-.5 else 2 if d>.5 else 1
            prior=normalized(self.prev@self.trans[direction])
            p=softmax((1.-self.mix)*np.log(np.maximum(obs,1e-12))+self.mix*np.log(prior))
        coherent=condition_counts(p,total) if valid_total else None
        pred=coherent if coherent is not None else p
        # A non-integral/missing aggregate is explicitly marked unconditioned;
        # do not propagate an unsupported exact count assumption to next step.
        self.prev=pred.copy() if coherent is not None else None
        self.prev_total=float(total) if coherent is not None else None
        return pred,coherent is not None
    def step(self,x,total,*,reset=False):
        return self.step_from_logits(self.network_logits(x),total,reset=reset)

class OccupancyInference:
    """Three causal count heads and calibrated state reconstruction.

    The lagged head learns the prior interval count using today's thermal
    evidence (which can arrive one call late). Propagate it through learned
    count transitions, condition on the now-observed total, and blend with
    the direct posterior using a validation-selected mixture. Future rewarded
    occupancy is a separate prediction; no unknown future total is supplied.
    """
    def __init__(self,models):
        self.direct=CountEstimator(models['now']);self.future=CountEstimator(models['future'])
        self.lagged=CountEstimator(models['lagged']) if 'lagged' in models else None
        self.beta=float(models.get('lagged_mix',0.))
        self.prev_total=None
    def reset(self):
        self.direct.reset();self.future.reset()
        if self.lagged:self.lagged.reset()
        self.prev_total=None
    def step(self,x,total,*,reset=False):
        if reset:self.reset()
        now,ok=self.direct.step(x,total)
        # Reconstruct count state one gateway tick behind using the observed
        # previous aggregate, then propagate probabilistically. Never use an
        # evaluator's actual previous room labels in the deployed filter.
        if self.lagged is not None and self.beta>0 and self.prev_total is not None and ok:
            prior_raw=softmax(self.lagged.network_logits(x)/self.lagged.T)
            previous=condition_counts(prior_raw,self.prev_total)
            if previous is not None:
                d=float(total)-self.prev_total;di=0 if d<-.5 else 2 if d>.5 else 1
                propagated=condition_counts(previous@self.direct.trans[di],total)
                if propagated is not None:
                    # Mixture of two coherent joints: each has this exact total.
                    now=(1.-self.beta)*now+self.beta*propagated
        self.prev_total=float(total) if ok else None
        future=softmax(self.future.network_logits(x)/self.future.T)
        return now,future,ok
