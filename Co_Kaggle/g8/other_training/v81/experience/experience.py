"""Online room transition knowledge base. Only gateway-visible data and emitted actions.

The physical model remains the extrapolator. Interpolate its errors on supported
dry-cooling/coast examples, with independent prequential admission. No new
occupancy authorization, heating model, simulator access or reward feedback.
"""
import numpy as np
import math

V81_EXPERIENCE_ENABLED = True
V81_EXPERIENCE_CONTROL = True

class V81Experience:
    """One bounded archive per policy/building; speculative actor snapshots share
    a read-only reference. Only the outer policy wrapper writes after dispatch.
    Feature units: K, K, K, K, persons, K/kW, dimensionless, kW/K, kW.
    """
    F = 9
    K = 8
    BANK = 128
    EVAL_MIN = 16
    # Regularization scales, not fixed building physics or comfort targets.
    SCALE_FLOOR = np.array([.25,.5,.025,.025,.25,.025,.025,.01,.05],np.float32)

    def __init__(self,n,nc,nd,capacity=8640,bank=None,nobs=0):
        self.n = int(n)
        self.bank = int(self.BANK if bank is None else bank)
        # up to 48 MiB for complete room records + building action vectors
        self.capacity = min(int(capacity), 48*1024**2//(4*(self.n*(self.F+3)+nc+nd+nobs+3)))
        if self.capacity < self.K+2 or self.bank < self.K:
            raise ValueError('experience capacity')
        self.rows = np.zeros((self.capacity,self.n,self.F+3),np.float32)
        self.cmd = np.zeros((self.capacity,nc),np.float32)
        self.discrete = np.zeros((self.capacity,nd),np.int32)
        self.keys = np.full(self.capacity,-1,np.int32)
        self.observations = np.zeros((self.capacity,nobs),np.float32)
        self.index = np.full((2,self.n,self.bank),-1,np.int32)
        self.ptr = np.zeros((2,self.n),np.int64)
        self.eval_n = np.zeros((2,self.n),np.int64)
        self.err_native = np.zeros((2,self.n))
        self.err_local = np.zeros((2,self.n))
        self.pending = {}
        self.last = None
        self.writes = 0

    def __deepcopy__(self,memo):
        # Actor snapshot/rollback is read-only with respect to the archive.
        memo[id(self)] = self
        return self

    def break_sequence(self):
        self.pending.clear()
        self.last = None

    def observe(self,key,temperature,people,now):
        """Open decision k; only a contiguous k-2 prediction gets a label."""
        if self.last is not None and (key-self.last)%2016 != 1:
            self.break_sequence()
        self.last = key
        for p in self.pending.values():
            p['stable'] &= (p['people']==people and p['now']==now)
        p = self.pending.pop(key,None)
        if p is None:return
        x,pred,local,support,mode = (p[k] for k in ('x','pred','local','support','mode'))
        valid = np.isfinite(temperature) & np.isfinite(pred) & np.isfinite(x).all(axis=1)
        res = np.asarray(temperature)-pred
        # Evaluate the prediction made BEFORE the target became observable.
        scored = valid & support & p['stable'] & (mode>=0)
        for typ in (0,1):
            i = np.flatnonzero(scored & (mode==typ))
            q = np.minimum(self.eval_n[typ,i]+1,128)
            alpha = 1./q
            self.err_native[typ,i] += alpha*(np.abs(res[i])-self.err_native[typ,i])
            self.err_local[typ,i] += alpha*(np.abs(res[i]-local[i])-self.err_local[typ,i])
            self.eval_n[typ,i] += 1
        j = self.writes % self.capacity
        # A ring overwrite invalidates all references to that slot.
        if self.writes >= self.capacity:self.index[self.index==j] = -1
        self.rows[j,:,:self.F] = x
        self.rows[j,:,self.F] = pred
        self.rows[j,:,self.F+1] = temperature
        self.rows[j,:,self.F+2] = p['measured']
        self.cmd[j] = p['c'];self.discrete[j] = p['d'];self.keys[j] = p['key']
        self.observations[j] = p['obs']
        self.writes += 1
        # Record all valid transitions, but only stable dry/off samples enter
        # the prediction index. No heating correction from an unverified tank.
        for typ in (0,1):
            ids = np.flatnonzero(valid & p['stable'] & (mode==typ))
            if len(ids):
                recent=self.bank//2
                slot=self.ptr[typ,ids]%recent
                evicted=self.index[typ,ids,slot].copy()
                old_seen=self.ptr[typ,ids]-recent+1
                # Move evicted recent examples into a deterministic reservoir
                # of earlier days. No historic row appears in both halves.
                old=np.maximum(1,old_seen)
                h=(old*1103515245+(ids+1)*2654435761+typ*48271)&0x7fffffff
                choice=np.where(old_seen<=self.bank-recent,old_seen-1,h%old)
                save=(evicted>=0)&(old_seen>0)&(choice<self.bank-recent)
                self.index[typ,ids[save],recent+choice[save]]=evicted[save]
                self.index[typ,ids,slot]=j
                self.ptr[typ,ids]+=1

    def enqueue(self,key,x,pred,mode,measured,c,d,people,now,obs=None):
        if self.last != key:return
        obs=np.empty(0,np.float32) if obs is None else np.asarray(obs,np.float32)
        if obs.shape!=(self.observations.shape[1],):return
        delta,support = self.interpolate(x[None,:,:],mode[None,:],np.arange(self.n))
        self.pending[(key+2)%2016]=dict(x=x.copy(), pred=pred.copy(),
            local=delta[0].copy(),support=support[0].copy(),mode=mode.copy(),
            measured=measured.copy(),c=c.copy(),d=d.copy(),people=people,
            now=now,stable=True,key=key,obs=obs.copy())

    def interpolate(self,x,mode,ids):
        """Local constant kernel regression (interpolation of physical residual).
        Samples include a recent ring and a deterministic reservoir of older
        examples of the same room and action family; scales are learned.
        Outside observed feature support, return the native prediction.
        """
        x=np.asarray(x,dtype=np.float32);mode=np.asarray(mode);ids=np.asarray(ids,dtype=int)
        nrow,nroom,_=x.shape
        out=np.zeros((nrow,nroom),float);ok=np.zeros_like(out,dtype=bool)
        if self.writes<self.K:return out,ok
        for typ in (0,1):
            if not np.any(mode==typ):continue
            bank=self.index[typ,ids]
            valid=bank>=0
            if not np.any(valid.sum(1)>=self.K):continue
            data=self.rows[np.maximum(0,bank),ids[:,None]]
            a=data[:,:,:self.F]
            y=np.where(valid,data[:,:,self.F+1]-data[:,:,self.F],0.)
            count=valid.sum(1).clip(min=1)
            mean=np.where(valid[:,:,None],a,0.).sum(1)/count[:,None]
            var=np.where(valid[:,:,None],(a-mean[:,None])**2,0.).sum(1)/count[:,None]
            scale=np.maximum(np.sqrt(var),self.SCALE_FLOOR)
            low=np.where(valid[:,:,None],a,np.inf).min(1)
            high=np.where(valid[:,:,None],a,-np.inf).max(1)
            # Do not extrapolate using an arbitrary nearest observation.
            within=((x>=low[None]-.25*scale[None])&(x<=high[None]+.25*scale[None])).all(2)
            dist=np.zeros((nrow,nroom,self.bank),np.float32)
            for f in range(self.F):
                dist+=((x[:,:,f,None]-a[None,:,:,f])/scale[None,:,None,f])**2
            dist/=self.F
            dist=np.where(valid[None],dist,np.inf)
            ix=np.argpartition(dist,self.K-1,axis=2)[:,:,:self.K]
            dd=np.take_along_axis(dist,ix,axis=2)
            yy=np.take_along_axis(np.broadcast_to(y,(nrow,)+y.shape),ix,axis=2)
            supported=(mode==typ)&within&np.isfinite(x).all(2)&(dd.max(2)<=1.)
            w=np.exp(-dd);w=np.where(np.isfinite(w),w,0.)
            mass=w.sum(2)
            d=np.divide((w*yy).sum(2),mass,out=np.zeros_like(mass),where=mass>0)
            # Conservative shrink toward physics as distance grows. No
            # arbitrary learned change outside measured local residual range.
            d*=np.minimum(1.,mass/self.K)
            out=np.where(supported,d,out)
            ok|=supported
        return out,ok

    def rank_delta(self,x,mode,ids,eligible):
        d,ok=self.interpolate(x,mode,ids)
        eligible=np.asarray(eligible,bool)
        if eligible.sum()<2:return None
        # Every compared eligible candidate must have evidence for a given
        # room, so unsupported actions are not unfairly penalized or favored.
        trust=(self.eval_n[:,ids]>=self.EVAL_MIN)&(self.err_local[:,ids]<self.err_native[:,ids])
        trusted=(mode>=0)&trust[np.clip(mode,0,1),np.arange(len(ids))[None,:]]
        common=np.all((trusted & ok)[eligible],axis=0)
        if not common.any():return None
        # The local prediction is allowed only after it has beaten uncorrected
        # physics on its own completed forecasts (not fitted training error).
        d[:,~common]=0.
        d[~eligible]=0.
        if not np.isfinite(d).all() or not np.any(d):return None
        return d


def _v81_context(actor,current,idle,outside,sl):
    r=actor.response
    count=np.full(len(current), actor.ctx_people/max(1,actor.total_zones))
    p=getattr(actor,'_v72_prediction',None)
    if isinstance(p,dict) and p.get('supported',False):
        q=p.get('expected_count_action',p.get('count_action'))
        if q is not None and np.shape(q)==(actor.total_zones,) and np.isfinite(q).all():
            count=np.asarray(q,dtype=float)[sl]
    return np.stack((current,np.broadcast_to(outside,np.shape(current))-current,
                     idle-current,r.last_delta[sl],count,r.gain[sl],r.memory[sl]),axis=-1)

def _v81_features(context,air,intercept,current):
    c=np.broadcast_to(context,air.shape+(context.shape[-1],))
    return np.concatenate((c,air[...,None],(intercept-air*current)[...,None]),axis=-1)

def _v81_rank_delta(actor,current,idle,outside,sl,returning,run,sat,recirc,air,valve,cost,forecast_risk):
    db=getattr(actor,'_v81_experience',None)
    if (not globals().get('V81_EXPERIENCE_ENABLED',True) or not globals().get('V81_EXPERIENCE_CONTROL',True) or db is None or
            not actor.ctx_now or actor.ctx_empty or actor.ctx_eod_off or actor.holiday_mode or
            forecast_risk or getattr(actor,'_v73_planner_blocked',True) or
            getattr(actor,'_dayrx_failed',False) or not np.any(np.isfinite(cost))):
        return None
    if not np.any(db.eval_n[:,sl]>=db.EVAL_MIN):return None
    eligible=np.isfinite(cost)
    # Do not compare heating/mixed alternatives with a dry-only learned model.
    if np.any(valve[eligible]>1e-8) or np.any(air[~run]!=0.):return None
    supply=np.minimum(sat,recirc*returning+(1.-recirc)*outside)
    intercept=air*supply[:,None]
    net=intercept-air*current
    if np.any(net[eligible]>1e-8):return None
    mode=np.where(air>0.,1,0)
    x=_v81_features(_v81_context(actor,current,idle,outside,sl),air,intercept,current)
    return db.rank_delta(x,mode,np.arange(sl.start,sl.stop),eligible)


def _v81_public_frame(actor,b,obs):
    if not getattr(b,'_v73_complete_mapping',False):return None
    hod,dow=actor._decode_time(b,obs)
    if dow not in range(7) or not np.isfinite(hod) or abs(hod*12-round(hod*12))>1.e-3:return None
    zones=[z for u in b.ahus for z in u['zones']]
    temperature=np.array([b._value(obs,z['temperature'])*b.zone_std+b.zone_mean for z in zones])
    people=b._value(obs,b.fields.get('num_occupants'))
    now=b._value(obs,b.fields.get('comfort_mode_now'))
    if (not np.isfinite(temperature).all() or np.any((temperature<240)|(temperature>340)) or
            not np.isfinite(people) or people<0 or not np.isfinite(now)):
        return None
    return (int(dow)*288+round(hod*12)%288,temperature,float(people),bool(now>=.5))


def _v81_record(db,actor,b,frame,action,obs):
    key,measured,people,now=frame
    r=actor.response
    if (r is None or not getattr(actor,'_v72_called',False) or actor._v72_call_tick!=key or
            r.last.shape!=measured.shape or not np.allclose(r.last,measured,rtol=0,atol=1.e-6)):
        return
    q=r._v72_predict_contract
    cur=np.asarray(q['cur']);idle=np.asarray(q['idle'])
    air=np.asarray(r.pending[1]);intercept=np.asarray(r.pending[0])
    c=np.asarray(action['continuous_action'],np.float32);d=np.asarray(action['discrete_action'],np.int32)
    if not (all(np.isfinite(v).all() and v.shape==measured.shape for v in (cur,idle,air,intercept,r.gain))
            and np.isfinite(c).all() and np.all(abs(c)<=1) and np.all((d==0)|(d==1))):return
    ctx=np.empty((db.n,7));mode=np.full(db.n,-1,np.int8)
    for i,u in enumerate(b.ahus):
        sl=actor.slices[id(u)]
        outside=actor.ctx_outdoor[i]
        ctx[sl]=_v81_context(actor,cur[sl],idle[sl],outside,sl)
        # Match the final quantized command, never the speculative V71 action.
        pk=math.sqrt(max(0.,5.*(1.+float(c[u['pressure']]))))
        damper=np.array([(1.+float(c[z['damper']]))*.5 for z in u['zones']])
        flow=actor.AIR*pk*damper if d[u['run']] else np.zeros(len(damper))
        # If hardware/projection does not agree with the native model, retain
        # the record but exclude its residual from dry/off training.
        if not np.allclose(flow,air[sl],rtol=2e-6,atol=2e-6):continue
        no_heat=(not d[b.water_run]) or all(c[z['valve']]<=-1.+1e-7 for z in u['zones'])
        limits=actor._running_limits()
        cap=min(.70,limits.max_recirc if limits is not None else .70)
        recirc=min(cap,(1.+float(c[u['recirc']]))*.5)
        sat=295.+10.*float(c[u['supply']])
        supply=min(sat,recirc*float(actor.areas[id(u)]@cur[sl])+(1.-recirc)*outside)
        dry_intercept=flow*supply
        if no_heat and np.allclose(intercept[sl],dry_intercept,rtol=2e-6,atol=2e-6) and np.all(intercept[sl]-air[sl]*cur[sl]<=1e-7):
            mode[sl]=np.where(air[sl]>0.,1,0)
    x=_v81_features(ctx,air,intercept,cur)
    pred=(idle+r.gain*intercept)/(1.+r.gain*air)
    db.enqueue(key,x,pred,mode,measured,c,d,people,now,obs)


class TransferPolicy(TransferPolicy):
    """Own the building knowledge base outside tank transaction snapshots."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.v81_experience=None

    def get_action(self,obs):
        if not globals().get('V81_EXPERIENCE_ENABLED',True):return super().get_action(obs)
        initial=self.actor;b=self.baseline;db=self.v81_experience;frame=None
        try:
            frame=_v81_public_frame(initial,b,obs)
            if frame is not None:
                if db is None:
                    db=self.v81_experience=V81Experience(len(frame[1]),b.n_continuous,b.n_discrete,nobs=len(obs))
                if len(frame[1])!=db.n:raise ValueError('mapping changed')
                db.observe(*frame)
            elif db is not None:db.break_sequence()
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError):
            if db is not None:db.break_sequence()
            frame=None
        initial._v81_experience=db if frame is not None else None
        try:
            action=super().get_action(obs)
        finally:
            self.actor._v81_experience=None
            initial._v81_experience=None
        if frame is not None:
            try:_v81_record(db,self.actor,b,frame,action,obs)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError):
                db.break_sequence()
        return action
