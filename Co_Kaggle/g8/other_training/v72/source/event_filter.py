"""Learned signed room occupancy-event likelihood and fixed-lag Bayesian filter.

Thermal residual at t empirically signatures room count change from t-2 to
t-1. The filter revises the latent previous count using that evidence and
projects to the current publicly observed total without needing future
measurements. Room identities never enter features or transition parameters.
"""
from collections import deque
import math
import numpy as np
from occupancy_model import CountEstimator,condition_counts,softmax,normalized
EVENT_ROOM=('innovation_centered_kW','innovation_kW','stable','delta_measured_K',
            'gain_K_per_kW','thermal_memory','prediction_sigma_K','observed_net_kW',
            'pending_net_kW','response_last_power_kW','observed_conductance_kW_per_K',
            'pending_conductance_kW_per_K','previous1_damper_cmd','previous1_valve_cmd',
            'previous1_ahu_run','previous1_water_run','previous1_water_pressure_cmd')
class EventFeatures:
    """Physical residual and preceding service changes, no absolute clock/location."""
    def __init__(self,room_features,global_features):
        self.room=list(room_features);self.glob=list(global_features)
        self.idx=[self.room.index(k) for k in EVENT_ROOM]
        self.past=deque(maxlen=2);self.n=None
        self.tank=self.glob.index('measured_tank_K')
        self.innov=self.room.index('innovation_centered_kW')
    def reset(self):
        self.past.clear();self.n=None
    def one(self,x,xmask,g,gmask,*,reset=False):
        X=np.asarray(x,float);valid=np.asarray(xmask,bool)&np.isfinite(X);G=np.asarray(g,float);gv=np.asarray(gmask,bool)&np.isfinite(G)
        n=len(X)
        if reset or self.n!=n:self.reset()
        self.n=n
        now=np.where(valid[:,self.idx],X[:,self.idx],0.);mask=valid[:,self.idx].astype(float)
        tank=float(G[self.tank]) if gv[self.tank] else 0.;tv=bool(gv[self.tank])
        past=list(self.past);lag=[]
        for l in (1,2):
            old,om,ot,ov=past[-min(l,len(past))] if past else (now,mask,tank,tv)
            lag.extend([np.where((mask>0)&(om>0),now-old,0.),mask*om,np.full((n,1),tank-ot if tv and ov else 0.),np.full((n,1),float(tv and ov))])
        # Suppress building-wide common mode via same-time median and explicit
        # centered innovation from native thermal model, which may encode
        # broad weather/plant changes. Keep validity masks for abstention.
        rel=[]
        for i,k in enumerate(EVENT_ROOM):
            if k not in ('innovation_kW','delta_measured_K','observed_net_kW','pending_net_kW','response_last_power_kW'):continue
            ok=mask[:,i]>0.;mid=np.median(now[ok,i]) if ok.any() else 0.
            rel.append(np.where(ok,now[:,i]-mid,0.))
        out=np.concatenate([now,mask,np.column_stack(rel),*lag],axis=1)
        self.past.append((now.copy(),mask.copy(),tank,tv))
        # Core current residual evidence unavailable: classifier likelihood
        # must abstain for that room rather than invent a zero residual.
        support=valid[:,self.innov]
        return out.astype(np.float32),support.copy()

def _condition_nonnegative_columns(p,total):
    """Exact constrained categorical marginals preserving impossible zeros."""
    p=np.asarray(p,float);R,Q=p.shape;K=Q-1
    if not math.isfinite(float(total)):return None
    N=int(round(total))
    if abs(total-N)>1e-5 or not 0<=N<=R*K or not np.isfinite(p).all() or np.any(p<0):return None
    support=p>0
    if np.any(~support.any(axis=1)):return None
    k=np.arange(Q);lo=np.min(np.where(support,k,K+1),axis=1);hi=np.max(np.where(support,k,-1),axis=1)
    if N<lo.sum() or N>hi.sum():return None
    if N==lo.sum() or N==hi.sum():
        out=np.zeros_like(p);out[np.arange(R),lo if N==lo.sum() else hi]=1.;return out
    logw=np.full_like(p,-np.inf);logw[support]=np.log(p[support]);a,b=-50.,50.
    for _ in range(32):
        m=(a+b)/2.;tilted=softmax(logw+m*k)
        if (tilted@k).sum()<N:a=m
        else:b=m
    tilted=softmax(logw+(.5*(a+b))*k)
    pre=np.zeros((R+1,N+1));post=pre.copy();pre[0,0]=post[R,0]=1.
    for i in range(R):
        v=np.convolve(pre[i],tilted[i])[:N+1];pre[i+1]=v/max(v.sum(),1e-300)
        j=R-i-1;v=np.convolve(post[j+1],tilted[j])[:N+1];post[j]=v/max(v.sum(),1e-300)
    out=np.zeros_like(p)
    for i in range(R):
        for j in np.flatnonzero(support[i,:min(K,N)+1]):
            t=N-j;out[i,j]=tilted[i,j]*np.dot(pre[i,:t+1],post[i+1,t::-1])
    s=out.sum(axis=1,keepdims=True)
    if np.any(s<=0) or not np.isfinite(s).all():return None
    out/=s
    if abs(float((out@k).sum())-N)>1e-7*max(1,N):raise ArithmeticError('event aggregate invariant')
    return out

def count_transition(prior,old_total,new_total,transition,likelihood=None):
    """Approximate joint filtering with exact aggregate delta and count support.

    First compute each room's feasible joint over (old count,new count).
    Condition signed event marginals on the known aggregate change, marginalize
    to new count, then enforce the new public count. Room swaps (opposite
    signed changes summing to zero) remain possible. No private state supplied.
    """
    prior=np.asarray(prior,float);R,Q=prior.shape;K=Q-1
    if not all(math.isfinite(float(x)) for x in (old_total,new_total)):return None
    delta=float(new_total)-float(old_total);di=0 if delta<-.5 else 2 if delta>.5 else 1
    A=np.asarray(transition[di],float)
    event_idx=np.arange(Q)[None,:]-np.arange(Q)[:,None]+K
    if likelihood is None:likelihood=np.ones((R,2*K+1),float)
    L=np.asarray(likelihood,float)
    if L.shape!=(R,2*K+1) or not np.isfinite(L).all() or np.any(L<0):return None
    joint=prior[:,:,None]*A[None,:,:]*L[:,event_idx]
    event_mass=np.zeros((R,2*K+1),float)
    for d in range(2*K+1):event_mass[:,d]=joint[:,event_idx==d].sum(axis=1)
    post_d=_condition_nonnegative_columns(event_mass,delta+K*R)
    if post_d is None:return None
    factor=np.divide(post_d,event_mass,out=np.zeros_like(post_d),where=event_mass>0)
    count=np.sum(joint*factor[:,event_idx],axis=1)
    result=_condition_nonnegative_columns(count,new_total)
    return result if result is not None else condition_counts(count,new_total)

class LearnedEventFilter:
    """Fixed-lag revision + current projection; learned observation likelihood."""
    def __init__(self,art):
        self.art=art;self.K=int(art['K']);self.Q=self.K+1
        self.prior_class=np.asarray(art['weighted_event_prior'],float)
        self.trans=np.asarray(art['transition'],float);self.future_trans=np.asarray(art['future_transition'],float)
        self.strength=float(art['likelihood_strength'])
        # Event classes shifted by K, support 0..2K, no transition smoothing
        # in classifier itself (transitions handled physically below).
        head={'network':art['network'],'temperature':1.,'transition_mix':0.,'transition':np.tile(np.eye(2*self.K+1),(3,1,1)).tolist()}
        self.net=CountEstimator(head);self.reset()
    def reset(self):
        self.p_lag=None;self.prev_total=None;self.older_total=None
    def event_likelihood(self,x,support):
        z=self.net.network_logits(x)
        l=softmax(self.strength*(z-np.log(np.maximum(self.prior_class,1e-12))))
        support=np.asarray(support,bool)
        l=np.where(support[:,None],l,1./l.shape[1])
        return l
    def step_likelihood(self,like,total,*,reset=False):
        if reset:self.reset()
        R=len(like)
        initial=condition_counts(np.full((R,self.Q),1./self.Q),total)
        if initial is None:
            self.reset();q=np.full((R,self.Q),1./self.Q);return q,q.copy(),False
        if self.prev_total is None:
            q=initial;self.p_lag=q;self.older_total=None;self.prev_total=float(total)
            return q,q@self.future_trans[1],True
        if self.older_total is None:
            previous=self.p_lag
        else:
            previous=count_transition(self.p_lag,self.older_total,self.prev_total,self.trans,like)
            if previous is None:
                previous=condition_counts(np.full((R,self.Q),1./self.Q),self.prev_total)
        current=count_transition(previous,self.prev_total,total,self.trans)
        if current is None:current=initial
        direction=0 if total<self.prev_total else 2 if total>self.prev_total else 1
        future=normalized(current@self.future_trans[direction])
        self.p_lag=previous;self.older_total=self.prev_total;self.prev_total=float(total)
        return current,future,True
    def step(self,x,total,support,*,reset=False):
        return self.step_likelihood(self.event_likelihood(x,support),total,reset=reset)
