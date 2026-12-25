"""Bounded streaming V72 shadow count prediction (NumPy only).

Past original posterior observations, never modified forecasts, enter history.
Current clock10 uses captured preconditioning factors with exactly one total
conditioning. Future trajectory10 uses incremental strictly-earlier-slot
distance sums and completed historical day target distributions. No action.
"""
import copy
import math
import numpy as np
from .frozen_config import V72_TRAJECTORY_CLOCK10_WEIGHTS, V72_TRAJECTORY_OFFSETS

# Engineering envelopes only; not room capacities or learned population limits.
V72_TRAJECTORY_HISTORY_BYTES = 32 * 1024 * 1024
V72_TRAJECTORY_SCRATCH_BYTES = 16 * 1024 * 1024
V72_TRAJECTORY_MAP_WORK = 2_000_000


def v72_trajectory_joint_map(p):
    """Same constrained product-of-marginals decoder as frozen research.
    Shape R x (N+1), where N is the observed aggregate, not a room cap.
    """
    p = np.asarray(p, dtype=float)
    R, C = p.shape
    N = C - 1
    if R * C * C > V72_TRAJECTORY_MAP_WORK:
        return None
    dp = np.full(C, -np.inf)
    dp[0] = 0.
    back = np.zeros((R, C), np.int32)
    l = np.where(p > 0, np.log(np.maximum(p, 1.e-300)), -np.inf)
    for i in range(R):
        nxt = np.full_like(dp, -np.inf)
        for k in range(C):
            v = dp[:C-k] + l[i, k]
            better = v > nxt[k:]
            nxt[k:] = np.where(better, v, nxt[k:])
            back[i, k:] = np.where(better, k, back[i, k:])
        dp = nxt
    if not np.isfinite(dp[N]):
        return None
    result = np.empty(R, np.int32)
    s = N
    for i in range(R-1, -1, -1):
        a = back[i, s]
        result[i] = a
        s -= int(a)
    if s != 0:
        raise ArithmeticError('V72 count MAP sum mismatch')
    return result


def v72_trajectory_condition_factor(a, delta):
    """Tilt original preconditioning factors, preserve their physical zeros,
    condition once under aggregate N; mirrors frozen vectorized research.
    """
    a = np.asarray(a, float)
    if (not np.isfinite(a).all() or np.any(a < 0)
            or np.any(a.sum(1) <= 0)):
        raise ValueError('invalid original factors')
    R, C = a.shape
    N = C - 1
    if N == 0:
        return np.ones_like(a)
    if R * C * C > V72_TRAJECTORY_MAP_WORK:
        raise ValueError('current shadow work envelope')
    a = a / a.sum(1, keepdims=True)
    z = np.where(a > 0, np.log(np.maximum(a, 1.e-300)), -np.inf)
    z += np.clip(delta, -1.5, 1.5)
    peak = z.max(1, keepdims=True)
    lse = peak + np.log(np.exp(z-peak).sum(1, keepdims=True))
    p = np.exp(z-lse)
    p /= p.sum(1, keepdims=True)
    pre = np.zeros((R+1, C))
    suf = np.zeros_like(pre)
    pre[0, 0] = 1.
    suf[R, 0] = 1.
    for i in range(R):
        j = R-i-1
        for k in range(C):
            pre[i+1, k:] += pre[i, :C-k] * p[i, k]
            suf[j, k:] += suf[j+1, :C-k] * p[j, k]
        x = pre[i+1].sum()
        y = suf[j].sum()
        if min(x, y) <= 0:
            raise ArithmeticError('infeasible shadow factor total')
        pre[i+1] /= x
        suf[j] /= y
    out = np.zeros_like(p)
    for k in range(C):
        rev = C-k
        out[:, k] = p[:, k] * np.einsum('ri,ri->r', pre[:R, :rev],
                                        suf[1:, :rev][:, ::-1])
    if np.any(out.sum(1) <= 0):
        raise ArithmeticError('empty shadow marginal')
    out /= out.sum(1, keepdims=True)
    if not np.isclose((out @ np.arange(C)).sum(), N, atol=2.e-7, rtol=0):
        raise ArithmeticError('shadow expected count total mismatch')
    return out


class V72TrajectoryHistory:
    """Single-building causal profile bank with at most ten completed observed
    matching-type days each for weekdays and weekends.

    Candidate distance accumulators are incremental: 24/72-slot ring and
    cumulative prior-prefix sums, not quadratic whole-day recomputation.
    Completed arrays are immutable and may be shared across V71 transaction
    deep copies; current day and rolling accumulators are always copied.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self._completed = [[], []]
        self._weekdays = 0
        self._last_tick = None
        self._signature = None
        self._group = None
        self._current_p = None
        self._current_h = None
        self._current_valid = None
        self._candidates = ()
        self._ring = None
        self._sum_all = self._sum24 = self._sum72 = None
        self._prefix_count = 0
        self._future_disabled_day = False

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == '_completed':
                setattr(new, k, [list(d) for d in v])
            elif k == '_candidates':
                setattr(new, k, v)
            elif isinstance(v, np.ndarray):
                setattr(new, k, v.copy())
            else:
                setattr(new, k, copy.deepcopy(v, memo))
        return new

    def retained_bytes(self):
        n = 0
        for g in self._completed:
            for day in g:
                n += sum(x.nbytes for x in day)
        for k in ('_current_p','_current_h','_current_valid','_ring',
                  '_sum_all','_sum24','_sum72'):
            v = getattr(self, k)
            if isinstance(v, np.ndarray):
                n += v.nbytes
        return n

    @staticmethod
    def _clock(hour, weekday):
        if not (math.isfinite(float(hour)) and math.isfinite(float(weekday))):
            return None
        v, w = 12.*float(hour), float(weekday)
        n, wd = int(round(v)), int(round(w))
        if (abs(v-n) > 1.e-3 or abs(w-wd) > 1.e-3
                or not (0 <= n <= 288 and 0 <= wd <= 6)):
            return None
        slot = n % 288
        tick = wd*288+slot
        # Current count is the interval ending at this decision.
        observed_slot = (slot-1) % 288
        observed_wd = (wd-int(slot == 0)) % 7
        return tick, observed_slot, int(observed_wd >= 5)

    def _commit(self):
        if self._current_p is None:
            return
        arrays = (self._current_p, self._current_h, self._current_valid)
        for x in arrays:
            x.setflags(write=False)
        days = self._completed[self._group]
        days.append(arrays)
        self._completed[self._group] = days[-10:]
        if self._group == 0:
            self._weekdays += 1
        self._current_p = self._current_h = self._current_valid = None
        self._ring = self._sum_all = self._sum24 = self._sum72 = None
        self._candidates = ()

    def _start(self, R, C, group):
        self._group = group
        hist = self._completed[group]
        candidates = tuple((d, off, -.025*abs(off)-.045*(len(hist)-j-1))
                           for j,d in enumerate(hist)
                           for off in V72_TRAJECTORY_OFFSETS)
        D = len(candidates)
        need = 288*R*C*4 + 288*5 + (72+3)*D*(R+1)*2*8
        if self.retained_bytes()+need > V72_TRAJECTORY_HISTORY_BYTES:
            raise MemoryError('trajectory history byte envelope')
        self._current_p = np.zeros((288,R,C),np.float32)
        self._current_h = np.zeros(288,np.int32)
        self._current_valid = np.zeros(288,bool)
        self._candidates = candidates
        self._ring = np.zeros((72,D,R+1,2),float)
        self._sum_all = np.zeros((D,R+1,2),float)
        self._sum24 = self._sum_all.copy()
        self._sum72 = self._sum_all.copy()
        self._prefix_count = 0
        self._future_disabled_day = False

    def _grow(self, C):
        p = self._current_p
        if p.shape[-1] >= C:
            return
        # Include both temporarily live arrays during support growth.
        if self.retained_bytes()+288*p.shape[1]*C*4 > V72_TRAJECTORY_HISTORY_BYTES:
            raise MemoryError('trajectory growing support byte envelope')
        q = np.zeros((*p.shape[:2],C),np.float32)
        q[...,:p.shape[-1]] = p
        self._current_p = q

    def _clock_delta(self,p,s):
        R,C=p.shape
        rows=[]
        for d in self._completed[self._group]:
            if d[2][s]:
                x=np.zeros((R,C),np.float32)
                k=min(C,d[0].shape[-1])
                x[:,:k]=d[0][s,:,:k]
                rows.append(x)
        n=len(rows)
        if not n:
            return None,n
        # Frozen research uses float64 weights on float32 historical rows.
        hist=np.stack(rows)
        prof=np.einsum('d,drc->rc',np.full(n,1./n),hist,optimize=True)
        pool=prof.mean(0,keepdims=True)
        current=p.mean(0,keepdims=True)
        a=prof*n+pool+.005
        b=pool*n+pool+.005
        local=np.log(np.maximum(1.e-7,a))-np.log(np.maximum(1.e-7,b))
        local-=local.mean(0,keepdims=True)
        shape=np.log(pool*n+current+.005)-np.log(current*(n+1)+.005)
        unc=np.sqrt(np.clip(1-p.max(-1),0,1))[:,None]
        conf=n/(n+1)
        local=(np.clip(local,-1,1)*unc*conf).astype('float32')
        shape=(np.clip(shape,-1,1)*unc*conf).astype('float32')
        # Preserve frozen float32 trace then float64 weight application.
        w=np.asarray(V72_TRAJECTORY_CLOCK10_WEIGHTS,dtype=float)
        delta=np.stack([local,shape],axis=-1)@w
        return delta,n

    @staticmethod
    def _ratio(v):
        return np.divide(v[...,0],v[...,1],out=np.zeros_like(v[...,0]),
                         where=v[...,1]>1.e-10)

    def _future_and_advance(self,p,H,s):
        D=len(self._candidates)
        if D==0:
            return None,'no_matching_day_history'
        if self._future_disabled_day:
            return None,'future_resource_abstention'
        R,C=p.shape
        K=max(C,max(d[0].shape[-1] for d,_,_ in self._candidates))
        if D*R*K*4*12 > V72_TRAJECTORY_SCRATCH_BYTES:
            # Do not silently resume with incomplete prefix accumulators.
            self._future_disabled_day=True
            return None,'future_resource_envelope'
        q=np.zeros((D,R,K),np.float32)
        future=np.zeros_like(q)
        valid=np.zeros(D,bool)
        future_valid=np.zeros(D,bool)
        J=np.zeros(D,np.int32)
        penalty=np.zeros(D,float)
        for i,(d,off,pen) in enumerate(self._candidates):
            j=s+off
            k=d[0].shape[-1]
            penalty[i]=pen
            if 0<=j<288 and d[2][j]:
                q[i,:,:k]=d[0][j]
                J[i]=d[1][j]
                valid[i]=True
            jf=j+12
            if valid[i] and 0<=jf<288 and d[2][jf]:
                future[i,:,:k]=d[0][jf]
                future_valid[i]=True
        a=self._ratio(self._sum72)
        b=self._ratio(self._sum24)
        c=self._ratio(self._sum_all)
        recent_den=self._sum72[...,1]
        effective=recent_den/(recent_den+3.)
        room=effective[:,:R]*(.5*a[:,:R]+.2*b[:,:R]+.3*c[:,:R])
        now=((H-J)/(1+.5*(H+J)))**2
        agg=effective[:,R]*(.5*a[:,R]+.2*b[:,R]+.3*c[:,R])+.35*now*valid
        score=-6.*(.65*room+.35*agg[:,None])+penalty[:,None]
        result=None
        reason='no_aligned_history_target'
        if s+12>=288:
            reason='forecast_crosses_local_midnight'
        elif future_valid.any():
            score=np.where(future_valid[:,None],score,-1.e8)
            w=np.exp(score-score.max(0,keepdims=True))*future_valid[:,None]
            w/=w.sum(0,keepdims=True)
            result=np.einsum('dr,drc->rc',w,future,optimize=True).astype('float32')
            reason='trajectory10_completed_day_profile'
        # Strictly after forecasting, record observed old posterior discrepancy.
        v=np.zeros((R,K),np.float32)
        v[:,:C]=p
        d=.5*((np.sqrt(v[None])-np.sqrt(q))**2).sum(-1)
        conf=(.1+.9*np.maximum(1-v[None,:,0],1-q[:,:,0]))*valid[:,None]
        gw=(.1+.9*((H>0)|(J>0)))*valid
        err=np.zeros((D,R+1,2),float)
        err[:,:R,0]=d*conf
        err[:,:R,1]=conf
        err[:,R,0]=now*gw
        err[:,R,1]=gw
        t=self._prefix_count
        i=t%72
        old72=self._ring[i] if t>=72 else 0.
        old24=self._ring[(t-24)%72] if t>=24 else 0.
        self._sum72+=err-old72
        self._sum24+=err-old24
        self._sum_all+=err
        self._ring[i]=err
        self._prefix_count+=1
        return result,reason

    def _pack(self,p,map_count,future,reason,corrected,days,s,return_reason,H):
        count=np.arange(p.shape[-1])
        current=dict(supported=True,distribution=np.asarray(p).copy(),
                     count_values=count,expected_count=p@count,
                     map_count=map_count, map_supported=map_count is not None,
                     decoder='aggregate_constrained_product_of_marginals_MAP',
                     observed_aggregate=int(H),interval_minutes=(-5,0),
                     correction_applied=bool(corrected),reason=reason)
        if future is None:
            f=dict(supported=False,reason=return_reason,horizon_minutes=60,
                   interval_minutes=(55,60),
                   distribution=None,expected_count=None,mode_count=None,
                   conditioned_on_future_total=False)
        else:
            k=np.arange(future.shape[-1])
            f=dict(supported=True,reason=return_reason,horizon_minutes=60,
                   interval_minutes=(55,60),distribution=future.copy(),
                   count_values=k,expected_count=future@k,
                   mode_count=future.argmax(1),
                   decoder='unconditioned_per_room_marginal_mode',
                   conditioned_on_future_total=False)
        return dict(supported=True,method='clock10_current__trajectory10_future60',
                    controller_uses_prediction=False,current=current,
                    future_60min=f,completed_observed_weekdays=self._weekdays,
                    matching_history_days=int(days),observed_slot=s,
                    retained_history_bytes=self.retained_bytes())

    def step(self,posterior,raw_factor,head,hour,weekday,room_key=None):
        """One original supported sequential posterior, no future input.
        room_key identifies the same public ordered geometry/room list; reset
        on change. Invalid/discontinuous clocks reset only the shadow bank.
        """
        p=np.asarray(posterior,float)
        if not math.isfinite(float(head)):
            self.reset()
            return dict(supported=False,reason='invalid_current_aggregate',
                        controller_uses_prediction=False,current=None,future_60min=None)
        H=int(round(float(head)))
        if (p.ndim!=2 or p.shape[0]<1 or p.shape[1]!=H+1
                or H<0 or abs(float(head)-H)>1.e-5
                or not np.isfinite(p).all() or np.any(p<0)
                or not np.allclose(p.sum(1),1.,atol=1.e-8,rtol=0)
                or not np.isclose((p@np.arange(H+1)).sum(),H,atol=1.e-7,rtol=0)):
            self.reset()
            return dict(supported=False,reason='invalid_original_count_posterior',
                        controller_uses_prediction=False,current=None,future_60min=None)
        clock=self._clock(hour,weekday)
        reason='original_no_clock_history'
        if clock is None:
            self.reset()
            return self._pack(p,v72_trajectory_joint_map(p),None,reason,False,0,None,reason,H)
        tick,s,group=clock
        key=(p.shape[0],room_key)
        continuous=(self._last_tick is not None and
                    (tick-self._last_tick)%(7*288)==1 and self._signature==key)
        if not continuous:
            self.reset()
            reason='cold_or_discontinuous_history'
        else:
            reason='original_no_matching_history'
        self._signature=key
        try:
            if self._current_p is not None and s==0:
                self._commit()
            if self._current_p is None:
                self._start(len(p),p.shape[1],group)
            elif group!=self._group:
                raise ValueError('observed day clock inconsistent')
            self._grow(p.shape[1])
            p32=p.astype('float32')
            delta,days=self._clock_delta(p32,s)
            current=p
            corrected=False
            if (delta is not None and np.max(np.abs(delta))>0.
                    and raw_factor is not None and H>0):
                factor=np.asarray(raw_factor,float)
                if factor.shape!=p.shape:
                    raise ValueError('captured factor shape')
                try:
                    current=v72_trajectory_condition_factor(factor,delta)
                    corrected=True
                    reason='clock10_factor_correction'
                except (ValueError,ArithmeticError,FloatingPointError):
                    current=p
                    reason='shadow_factor_abstention'
            elif days and raw_factor is None:
                reason='original_missing_preconditioning_factor'
            future,f_reason=self._future_and_advance(p32,H,s)
            # Original frozen posterior only; no corrected marginal stored.
            self._current_p[s]=0.
            self._current_p[s,:,:p.shape[1]]=p32
            self._current_h[s]=H
            self._current_valid[s]=True
            self._last_tick=tick
            m=v72_trajectory_joint_map(current)
            return self._pack(current,m,future,reason,corrected,days,s,f_reason,H)
        except (MemoryError,ValueError,ArithmeticError,FloatingPointError,IndexError):
            self.reset()
            reason='trajectory_shadow_abstention'
            return self._pack(p,v72_trajectory_joint_map(p),None,reason,False,0,s,reason,H)
