"""Research-only V81 causal return/recovery integration.

No simulator, evaluator labels, reference commands or future observations are
opened here. Public memory commits exactly once after the selected V81
transaction. Preview calculations cannot advance the ring.
"""
import math
import collections
from pathlib import Path
import numpy as np
from stream_features import OnlineReturnFeatures
from portable_inference import PortableReturnHead

PRED_NAMES=['base_supported','scaled_supported','room_supported','room_evidence_supported','p_vacant_now','p_vacant_action','p_joint_vacant','expected_now','expected_action','present_p0','present_mean','present_sd','future60_supported','future60_p0','future60_mean','future60_sd','matching_days','complete_weekdays','admission_score','scaled_p0','scaled_p_action','scaled_p_joint','scaled_mean','scaled_action_mean','profile_urgency','profile_lead_slot','profile_matching_days']
HORIZONS=np.array([1,2,3,4,6,9,12,18,24,36],dtype=np.int32)
OP_NAMES=['native_air_relative','air_above_legal_floor_relative','air_cap_kw_per_K','native_ahu_running','min_damper','native_supply_K','native_ahu_peak','native_reheat_opening']
HISTORY=10*288+64
COAST=3
MISSING=127

def prediction_frame(actor,R):
    """Exact existing collector schema; no private or prospective label."""
    def vec(x):
        try:
            y=np.asarray(x,float)
            return y if y.shape==(R,) else np.full(R,np.nan)
        except (TypeError,ValueError):return np.full(R,np.nan)
    def scalar(x):
        try:
            v=float(x);return v if math.isfinite(v) else np.nan
        except (TypeError,ValueError):return np.nan
    p=getattr(actor,'_v72_prediction',None)
    z=np.full((R,len(PRED_NAMES)),np.nan,np.float32)
    z[:,0:3]=0.;z[:,12]=0.
    if not isinstance(p,dict):return z
    supported=bool(p.get('supported',False));z[:,0]=float(supported)
    sc=p.get('v75_scaled_prediction')
    if isinstance(sc,dict) and sc.get('supported',False):
        z[:,1]=1.
        for j,k in zip(range(19,24),('raw_p0','raw_p_action','raw_p_joint','expected_count_now','expected_count_action')):z[:,j]=vec(sc.get(k))
        z[:,3]=vec(sc.get('room_evidence_supported'))
    if supported:
        z[:,2]=vec(p.get('room_supported',getattr(actor,'_v72_room_valid',None)))
        if np.isfinite(z[:,2]).sum()==0:z[:,2]=vec(getattr(actor,'_v72_room_valid',None))
        for j,k in zip(range(4,9),('vacancy_now','vacancy_action','p_joint_vacant','expected_count_now','expected_count_action')):z[:,j]=vec(p.get(k))
        z[:,18]=vec(p.get('admission_score'))
        cp=p.get('count_prediction')
        if isinstance(cp,dict) and cp.get('supported',False):
            z[:,16]=scalar(cp.get('matching_history_days'));z[:,17]=scalar(cp.get('completed_observed_weekdays'))
            for part,cols in [('current',(9,10,11)),('future_60min',(13,14,15))]:
                d=cp.get(part)
                if not isinstance(d,dict) or not d.get('supported',False):continue
                q=np.asarray(d.get('distribution'),float)
                if q.ndim!=2 or q.shape[0]!=R or not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(1),1.,atol=2e-6):continue
                k=np.arange(q.shape[1]);mu=q@k;sd=np.sqrt(np.maximum(0.,q@(k*k)-mu*mu))
                z[:,cols[0]]=q[:,0];z[:,cols[1]]=mu;z[:,cols[2]]=sd
                if part=='future_60min':
                    if tuple(d['interval_minutes'])!=(55,60) or d.get('conditioned_on_future_total') is not False:raise ValueError('forecast contract')
                    z[:,12]=1.
    intent=getattr(actor,'_v73_planning_intent',None)
    if isinstance(intent,dict):
        z[:,24]=vec(intent.get('urgency'));z[:,25]=vec(intent.get('lead_slot'));z[:,26]=scalar(intent.get('matching_complete_days'))
    return z

def air_caps(actor,b,R):
    z=np.full(R,np.nan,np.float32);start=0
    for j,u in enumerate(b.ahus):
        n=len(u['zones']);sl=slice(start,start+n);start+=n
        area=np.asarray(actor.areas.get(id(u),np.full(n,1/n)),float)
        if area.shape!=(n,) or not np.isfinite(area).all() or area.sum()<=0:raise ValueError('area unavailable')
        area=area/area.sum();capv=actor.MAX_FLOW_M3_S
        if actor.adaptive_hvac and actor.hvac_id is not None:capv=actor.hvac_id.get_ahu_max_flow(j,emergency=False)
        z[sl]=np.minimum(actor.AIR*1.6,capv*actor.AIR_RHO_CP*area)
    if start!=R or not np.isfinite(z).all() or np.any(z<=0):raise ValueError('air cap invalid')
    return z

def issued_opportunity(actor,b,action,R):
    """Actual command/context; historical model only reads rows after commit."""
    c=action['continuous_action'];d=action['discrete_action'];z=np.full((R,len(OP_NAMES)),np.nan,np.float32)
    z[:,2]=air_caps(actor,b,R);start=0
    for u in b.ahus:
        n=len(u['zones']);sl=slice(start,start+n);start+=n
        run=bool(d[u['run']]);peak=math.sqrt(max(0.,5.*(1+float(c[u['pressure']]))))
        damper=np.array([.5*(1+float(c[q['damper']])) for q in u['zones']])
        lim=actor._running_limits();dmin=lim.min_damper if lim else .10
        flow=run*peak*damper
        z[sl,0]=flow;z[sl,1]=np.maximum(0.,flow-run*peak*dmin);z[sl,3]=float(run);z[sl,4]=dmin
        z[sl,5]=295.+10.*float(c[u['supply']]);z[sl,6]=peak
        z[sl,7]=[.5*(1+float(c[q['valve']])) for q in u['zones']]
    return z

def preview_features(stream,X,G,P):
    """Rollback just the touched ring slots, not the full building archive."""
    old_t=stream.t;old_names=stream.names
    p=(old_t+1)%stream.HISTORY;q=(old_t+1)%36
    a=stream.daily[p].copy();w=stream.weekday[p].copy();b=stream.short[q].copy()
    try:
        F=stream.step(X,G,P);names=list(stream.names)
        return F,names
    finally:
        stream.daily[p]=a;stream.weekday[p]=w;stream.short[q]=b
        stream.t=old_t;stream.names=old_names

def columns(X,G,rn,gn):
    return dict(zip(rn,np.asarray(X,float).T)),dict(zip(gn,np.asarray(G,float)))

def thermal_inputs(X,G,rn,gn):
    x,g=columns(X,G,rn,gn);R=len(X)
    return dict(cur=x['current_pred_K'],idle=x['idle_pred_K'],meas=x['measured_K'],gain=x['gain_K_per_kW'],
        mem=x['thermal_memory'],sigma=x['prediction_sigma_K'],out=x['outdoor_K'],delta=x['delta_measured_K'],
        net=x['observed_net_kW'],prior=x['previous1_ahu_run']>.5,occ=np.full(R,g['headcount_gateway']>0),
        now=np.full(R,g['schedule_now']>.5),head=np.full(R,g['headcount_gateway']/R),
        lo=g['comfort_low_K'],hi=g['comfort_high_K'],tank=g['measured_tank_K'])

def advance(x,f,gain,mem,air,supply,heat=0.):
    y=(f+gain*(air*supply+heat))/(1.+gain*air)
    return y,f+mem*(y-x)

def recover_lead(q,hot,fh,cold,fc,cap,WATER,DISCHARGE,safe):
    # Exact original physics proxy for 15 minutes plus conservative recovery.
    lo,hi=q['lo'],q['hi'];margin=2*np.maximum(q['sigma'],.02);g=q['gain'];m=q['mem'];out=q['out'];tank=q['tank']
    a=np.full(len(hot),MISSING,np.int16);b=a.copy()
    a[safe&(hot<=hi-margin)&(hot>=lo+margin)]=0
    b[safe&(cold<=hi-margin)&(cold>=lo+margin)]=0
    def step(x,f):
        hn=x>hi-margin;cn=x<lo+margin;on=hn|cn
        S=np.minimum(np.where(cn,305.,285.),.7*x+.3*out)
        heat=np.where(cn&np.isfinite(tank)&(tank>=310.)&(tank<=350.),
             np.minimum(WATER*np.maximum(0.,tank-S),cap*np.maximum(0.,DISCHARGE-S)),0.)
        return advance(x,f,g,m,np.where(on,cap,0.),S,heat)
    for k in range(1,37):
        if not np.any(safe&((a==MISSING)|(b==MISSING))):break
        hot,fh=step(hot,fh);cold,fc=step(cold,fc)
        a[(a==MISSING)&safe&(hot<=hi-margin)&(hot>=lo+margin)]=k
        b[(b==MISSING)&safe&(cold<=hi-margin)&(cold>=lo+margin)]=k
    lead=np.maximum(a,b)
    return np.where(safe&(lead<MISSING),lead+(lead>0),MISSING).astype(np.int16)

def floor_rollout(q,air,sat):
    g=q['gain'];m=q['mem'];cur=q['cur'];idle=q['idle'];margin=2*np.maximum(q['sigma'],.02)
    x=cur.copy();f=idle.copy();hot=cur.copy();fh=idle+margin;cold=cur.copy();fc=idle-margin
    for _ in range(COAST):
        x,f=advance(x,f,g,m,air,sat)
        hot,fh=advance(hot,fh,g,m,air,sat)
        cold,fc=advance(cold,fc,g,m,air,sat)
    return x,f,hot,fh,cold,fc

def physical_lead(q,cap,WATER,DISCHARGE):
    m=2*np.maximum(q['sigma'],.02)
    valid=np.ones(len(cap),bool)
    for x in ('cur','idle','gain','mem','sigma','out'):valid &= np.isfinite(q[x])
    valid &= np.isfinite(cap)&(cap>0)&(q['gain']>0)&(q['mem']>=0)&(q['mem']<=1)&(q['sigma']>=0)&(q['lo']+m<q['hi']-m)
    _,_,hot,fh,cold,fc=floor_rollout(q,np.zeros_like(cap),np.zeros_like(cap))
    safe=valid&(hot<=q['hi']+1.5)&(cold>=q['lo']-2.)
    return recover_lead(q,hot,fh,cold,fc,cap,WATER,DISCHARGE,safe)

def req_score(S,lead,tau):
    j=np.searchsorted(HORIZONS,np.asarray(lead,int)+COAST,side='left')
    score=np.take_along_axis(S,np.minimum(j,len(HORIZONS)-1)[:,None],axis=-1)[:,0]
    return (j<len(HORIZONS))&np.isfinite(score)&(score>=tau),score

class ThermalMemory:
    """Observed factual dry-floor error and observed native recovery duration.

    Each record stores the chosen command. Floor error matures at t+4; native
    time-to-comfort at t+38. Only older, same-room, similar public observations
    enter estimates. No future measurements used at candidate time.
    """
    def __init__(self,n,AIR):
        self.n=n;self.AIR=AIR;H=HISTORY;self.key=np.full(H,-1,np.int32);self.temp=np.full((H,n),np.nan,np.float32)
        self.ff=np.full((H,n,8),np.nan,np.float32);self.fp=np.full((H,n),np.nan,np.float32)
        self.fe=np.full((H,n),np.nan,np.float32);self.low=np.zeros((H,n),bool)
        self.occ=np.zeros((H,n),bool);self.now=np.zeros((H,n),bool);self.prior=np.zeros((H,n),bool)
        self.rf=np.full((H,n,9),np.nan,np.float32);self.rok=np.zeros((H,n),bool)
        self.ry=np.full((H,n),MISSING,np.int16);self.sign=np.zeros((H,n),np.int8)
        self.lo=np.full(H,np.nan);self.hi=np.full(H,np.nan);self.last=-1
        self.floor_donors=0;self.recovery_donors=0
    def observe(self,t,meas):
        s=t%HISTORY;self.key[s]=t;self.temp[s]=meas;self.ff[s]=np.nan;self.fp[s]=np.nan;self.fe[s]=np.nan;self.low[s]=False
        self.rf[s]=np.nan;self.rok[s]=False;self.ry[s]=MISSING;self.sign[s]=0;self.lo[s]=np.nan;self.hi[s]=np.nan
        self.last=t
        p=t-COAST-1
        if p>=0:
            idx=np.arange(p,p+COAST)%HISTORY
            if np.array_equal(self.key[idx],np.arange(p,p+COAST)):
                old=self.ff[idx];flow=old[:,:,6];sat=old[:,:,7]
                valid=np.all(self.low[idx],axis=0)&np.isfinite(self.fp[p%HISTORY])&np.isfinite(meas)
                valid &= np.max(np.abs(sat-sat[0]),axis=0)<=.25
                valid &= np.max(np.abs(flow-flow[0]),axis=0)<=np.maximum(.02,.10*flow[0])
                self.fe[p%HISTORY]=np.where(valid,meas-self.fp[p%HISTORY],np.nan)
                self.floor_donors+=int(valid.sum())
        p=t-38
        if p>=0:
            idx=np.arange(p,t+1)%HISTORY
            if np.array_equal(self.key[idx],np.arange(p,t+1)):
                lo=self.lo[p%HISTORY];hi=self.hi[p%HISTORY];temp=self.temp[idx]
                valid=self.rok[p%HISTORY]&np.isfinite(temp).all(0)&np.isfinite(lo)&np.isfinite(hi)
                inside=(temp>=lo)&(temp<=hi)
                good=inside[2:38]&inside[3:39]
                y=np.where(np.any(good,axis=0),np.argmax(good,axis=0)+1,37)
                self.ry[p%HISTORY]=np.where(valid,y,MISSING).astype(np.int16)
                self.recovery_donors+=int(valid.sum())
    def record(self,t,q,O):
        assert self.key[t%HISTORY]==t
        s=t%HISTORY
        floor=np.maximum(0,O[:,4])*np.maximum(0,O[:,6]);sat=O[:,5]
        dry=(q['out']>=sat)&(np.min(np.where(np.isfinite(q['cur']),q['cur'],-np.inf))>=sat)&(O[:,3]>.5)&np.isfinite(floor)&(floor>0)
        low=dry&(O[:,1]<=1e-5)&(O[:,7]<=1e-6)&np.isfinite(O[:,0])
        x,_,_,_,_,_=floor_rollout(q,self.AIR*floor,sat)
        self.ff[s]=self.floor_features(q,floor,sat);self.fp[s]=x;self.low[s]=low
        self.now[s]=q['now'];self.prior[s]=q['prior'];self.occ[s]=q['occ'];self.lo[s]=q['lo'];self.hi[s]=q['hi']
        # Active dry cooling recovery only: exact current public state and
        # actual named issued action. Never match heating to a cooling query.
        sign=np.where(q['cur']>q['hi'],1,np.where(q['cur']<q['lo'],-1,0));air=self.AIR*O[:,0]
        cool=(sign==1)&dry&(sat<q['cur'])&(O[:,7]<=1e-6)&(air>0)
        self.rok[s]=cool&np.isfinite(q['gain'])&np.isfinite(q['mem'])&(q['gain']>0)&(q['mem']>=0)&(q['mem']<=1)
        self.sign[s]=sign
        self.rf[s]=self.recovery_features(q,q['cur'],q['idle'],q['delta'],air,sat,O[:,7])
    @staticmethod
    def floor_features(q,floor,sat):
        return np.stack([q['meas'],q['out']-q['meas'],q['delta'],q['idle']-q['cur'],q['head'],q['net'],floor,sat],-1)
    @staticmethod
    def recovery_features(q,cur,idle,delta,air,sat,valve):
        ex=np.maximum(np.maximum(0,cur-q['hi']),q['lo']-cur)
        return np.stack([ex,q['out']-cur,cur-idle,delta,q['gain'],air,sat-cur,valve,q['head']],-1)
    def scales(self,feat,query,t,ids,floors):
        # Prior observations plus this query; no future row, no daily global
        # parameters. Same five-day normalization as the research adapter.
        ix=np.arange(max(0,t-5*288+1),t)%HISTORY
        v=feat[ix][:,ids].astype(np.float64);q=query.astype(np.float64)
        valid=np.isfinite(v);a=np.where(valid,v,0.)
        good=np.isfinite(q);n=valid.sum(0)+good
        sm=a.sum(0)+np.where(good,q,0.);s2=(a*a).sum(0)+np.where(good,q*q,0.)
        mu=np.divide(sm,n,out=np.zeros_like(q),where=n>0)
        var=np.divide(s2,n,out=np.zeros_like(q),where=n>0)-mu*mu
        return np.maximum(floors,np.sqrt(np.maximum(0,var)))
    def donors(self,t,offset=0):
        arr=t+offset-288*np.arange(1,11)[:,None]+np.array([-12,-6,-3,0,3,6,12])[None,:]
        i=arr%HISTORY;valid=(arr>=0)&(arr+38<t)&(self.key[i]==arr)
        return i,valid
    def floor_query(self,t,q,ids,floor,sat):
        # Query at a named legal floor, fixed SAT. All returned residuals
        # were realized under genuinely constant floor command.
        f=np.stack([q['meas'][ids],q['out'][ids]-q['meas'][ids],q['delta'][ids],q['idle'][ids]-q['cur'][ids],q['head'][ids],q['net'][ids],floor,sat],-1)
        idx,valid=self.donors(t);donor=self.ff[idx][:,:,ids];err=self.fe[idx][:,:,ids]
        scale=self.scales(self.ff,f,t,ids,np.array([.25,.75,.03,.05,.1,.15,.025,.5]))
        dist=np.mean(((donor-f)/scale)**2,axis=-1)
        match=valid[:,:,None]&np.isfinite(err)&np.isfinite(dist)&(dist<=4.)
        match&=(self.occ[idx][:,:,ids]==q['occ'][ids])&(self.prior[idx][:,:,ids]==q['prior'][ids])&(self.now[idx][:,:,ids]==q['now'][ids])
        match&=(np.abs(donor[:,:,:,7]-sat)<=1.)&(np.abs(donor[:,:,:,6]-floor)<=np.maximum(.03,.25*floor))
        # Dry supply bound exactly as previous floor research.
        match&=(q['out'][ids]>=sat)&(np.min(np.where(np.isfinite(q['cur']),q['cur'],-np.inf))>=sat)&(floor>0)
        w=np.where(match,np.exp(-.5*np.minimum(dist,100.))/np.arange(1,11)[:,None,None],0.)
        total=w.sum((0,1));tot2=(w*w).sum((0,1));c=np.where(match,err,0.)
        mu=np.divide((w*c).sum((0,1)),total,out=np.zeros(len(ids)),where=total>0)
        va=np.maximum(0,np.divide((w*c*c).sum((0,1)),total,out=np.zeros(len(ids)),where=total>0)-mu*mu)
        eff=np.divide(total*total,tot2,out=np.zeros(len(ids)),where=tot2>0)
        supported=(match.any(1).sum(0)>=2)&(match.sum((0,1))>=4)&(eff>=2)
        return mu,2.5*np.sqrt(va)+.02,supported
    def recovery_query(self,t,q,ids,cur,idle,delta,air,sat):
        # Candidate recovery context at the end of the planned 15m coast.
        ex=np.maximum(0.,cur-q['hi']);f=np.stack([ex,q['out'][ids]-cur,cur-idle,delta,q['gain'][ids],air,sat-cur,np.zeros(len(ids)),q['head'][ids]],-1)
        idx,valid=self.donors(t,COAST);donor=self.rf[idx][:,:,ids];y=self.ry[idx][:,:,ids]
        scale=self.scales(self.rf,f,t,ids,np.array([.15,.75,.05,.03,.05,.05,.5,.1,.1]))
        dist=np.mean(((donor-f)/scale)**2,axis=-1)
        match=valid[:,:,None]&(y<MISSING)&(self.sign[idx][:,:,ids]==1)&np.isfinite(dist)&(dist<=4.)
        match&=(np.abs(ex-donor[:,:,:,0])<=np.maximum(.3,.5*ex))&(cur>q['hi'])&(air>0)&(sat<cur)
        w=np.where(match,np.exp(-.5*np.minimum(dist,100.))/np.arange(1,11)[:,None,None],0.)
        total=w.sum((0,1));tot2=(w*w).sum((0,1))
        eff=np.divide(total*total,tot2,out=np.zeros(len(ids)),where=tot2>0)
        supported=(match.any(1).sum(0)>=2)&(match.sum((0,1))>=4)&(eff>=2)
        bins=np.array([1,2,3,6,12,24,36,37]);cdf=np.stack([np.divide((w*(y<=h)).sum((0,1)),total,out=np.zeros(len(ids)),where=total>0) for h in bins],1)
        upper=np.where(cdf[:,-1]>=.9,bins[np.argmax(cdf>=.9,axis=1)],37)
        return upper,supported

class IntegrationState:
    """Own mutable history outside all speculative storage transactions."""
    def __init__(self,R,rn,gn,model_dir,mode,cap=0):
        self.R=R;self.rn=list(rn);self.gn=list(gn);self.head=PortableReturnHead(model_dir)
        self.tau=float(self.head.manifest['thresholds']['recovery_15m_0.95_new'])
        assert self.head.manifest['horizon_steps']==HORIZONS.tolist()
        self.mode=mode;self.reset_history()
        self.count=collections.Counter();self.last_diagnostic={}
    def reset_history(self):
        self.stream=OnlineReturnFeatures(self.R,self.rn,self.gn,PRED_NAMES)
        self.thermal=None;self.clock=None;self.t=-1;self.frames={};self.previews={};self.current=None
        self.pulse=np.zeros(self.R,np.int16);self.latch=np.zeros(self.R,bool);self.last_patch=np.full(self.R,-1000,np.int32)
    def begin(self,frame,actor):
        self.frames={};self.previews={};self.current=frame;self.last_diagnostic={}
        if frame is None:
            self.reset_history();self.count['invalid_public_frame']+=1;return
        key,temp,people,now=frame
        if self.clock is not None and (key-self.clock)%2016!=1:
            self.reset_history();self.current=frame;self.count['sequence_reset']+=1
        self.t+=1;self.clock=key
        if self.thermal is None:self.thermal=ThermalMemory(self.R,actor.AIR)
        self.thermal.observe(self.t,np.asarray(temp,np.float32))
    def capture(self,actor,X,G):
        if self.current is None:return
        if X.shape!=(self.R,len(self.rn)) or G.shape!=(len(self.gn),):return
        self.frames[id(actor)]=(actor,X.copy(),G.copy())
        self.previews.pop(id(actor),None)
    def prepare(self,actor,b):
        if self.current is None:return None
        a=self.frames.get(id(actor))
        if a is None or a[0] is not actor or actor._v72_call_tick!=self.clock:return None
        cached=self.previews.get(id(actor))
        if cached is not None:return cached
        X,G=a[1:];P=prediction_frame(actor,self.R)
        if not np.allclose(X[:,self.rn.index('measured_K')],self.current[1],rtol=0.,atol=5e-5):return None
        F,names=preview_features(self.stream,X,G,P)
        if names!=self.head.manifest['feature_names']:raise ValueError('schema mismatch')
        raw,S=self.head.predict(F)
        if not np.isfinite(S).all() or np.any(np.diff(S,axis=1)>1.e-6):raise ValueError('survival invalid')
        q=thermal_inputs(X,G,self.rn,self.gn)
        cap=air_caps(actor,b,self.R)
        lead=physical_lead(q,cap,actor.WATER,actor.DISCHARGE)
        allowed,score=req_score(S,lead,self.tau)
        allowed &= q['now']&q['occ']
        # Optional model may use public calendar/history even when V72 base
        # unsupported, but critical causal thermal fields must be finite.
        for k in ('cur','idle','meas','out','gain','mem','sigma','net','delta'):allowed &= np.isfinite(q[k])
        # A pulse is at most three consecutive exposed decisions. A canceled or
        # completed pulse cannot renew until at least one native action has
        # been issued and its measured/pending thermal state is ready.
        margin=2*np.maximum(q['sigma'],.02)
        ready=(q['meas']>=q['lo']+margin)&(q['meas']<=q['hi']-margin)&(q['cur']>=q['lo']+margin)&(q['cur']<=q['hi']-margin)&(q['idle']>=q['lo']+margin)&(q['idle']<=q['hi']-margin)
        release=self.latch & (self.t-self.last_patch>=2)&ready
        recovery_block=self.latch&~release
        raw_allowed=allowed.copy()
        allowed &= ~recovery_block & (self.pulse<COAST)
        p=dict(actor=actor,X=X,G=G,P=P,F=F,S=S,raw=raw,lead=lead,allow=allowed,score=score,q=q,cap=cap,
               raw_allowed=raw_allowed,release=release,patches={},patch_rooms={},notes=collections.Counter(),details=[])
        p['notes']['pulse_recovery_block']+=int((raw_allowed&~allowed).sum())
        self.previews[id(actor)]=p;return p
    def thermal_gate(self,p,actor,sl,mask,native_air,supply,peak,dmin):
        """Learned corrections can only lengthen physical recovery or veto."""
        ids=np.arange(sl.start,sl.stop);q=p['q'];S=p['S'][sl];lead=p['lead'][sl].copy()
        local={k:(v[sl] if isinstance(v,np.ndarray) and v.shape==(self.R,) else v) for k,v in q.items()}
        floor=np.full(len(ids),peak*dmin)
        sat=np.full(len(ids),supply)
        # Query floor evidence is candidate-dependent; method matches only
        # previous dry floor trajectories observed at a common SAT.
        # Supply command must be physically dry; caller passes actual SAT.
        mu,unc,supported=self.thermal.floor_query(self.t,q,ids,floor,sat)
        center,ff,hot,fh,cold,fc=floor_rollout(local,actor.AIR*floor,sat)
        bound=np.maximum(np.maximum(hot-center,center-cold),unc)
        upper=center+mu+bound;lower=center+mu-bound
        # A learned estimate is never used to make the prior physical lead shorter.
        hi=local['hi'];lo=local['lo'];valid=supported&(upper<=hi+1.5)&(lower>=lo-2.)
        corrhot=np.maximum(hot,upper);corrcold=np.minimum(cold,lower)
        corrected=recover_lead(local,corrhot,fh+(corrhot-hot),corrcold,fc+(corrcold-cold),p['cap'][sl],actor.WATER,actor.DISCHARGE,valid)
        lead=np.where(supported,np.maximum(lead,corrected),lead)
        # Readiness under restoration of the named native cooling action.
        # Only the public historical empirical upper tail can extend lead;
        # unsupported recovery never creates a new permission.
        rhot=np.where(supported,corrhot,hot)
        rfree=np.where(supported,fh+(corrhot-hot),fh)
        upperlead,rsupport=self.thermal.recovery_query(self.t,q,ids,rhot,rfree,rhot-local['cur'],native_air,sat)
        lead=np.where(rsupport,np.maximum(lead,upperlead+1),lead)
        ok,_=req_score(S,lead,self.tau)
        if self.mode=='strict':
            ok &= supported & ((rhot<=hi)|rsupport)
        # Strict and adaptive always retain the original physical forecast gate.
        out=mask&ok
        p['notes']['thermal_floor_supported']+=int((mask&supported).sum())
        p['notes']['thermal_floor_unsupported']+=int((mask&~supported).sum())
        p['notes']['thermal_recovery_supported']+=int((mask&rsupport).sum())
        p['notes']['thermal_recovery_unsupported']+=int((mask&~rsupport).sum())
        p['notes']['thermal_veto_rooms']+=int((mask&~out).sum())
        return out,lead
    def commit(self,actor,b,action):
        if self.current is None:return
        p=self.prepare(actor,b)
        if p is None:
            self.count['no_selected_frame']+=1;self.reset_history();return
        P=prediction_frame(actor,self.R)
        sameP=np.array_equal(P,p['P'],equal_nan=True)
        if not sameP:
            self.count['preview_post_prediction_mismatch']+=1
            if p['patches']:self.count['selected_patch_feature_mismatch']+=1
            p['P']=P
        F=self.stream.step(p['X'],p['G'],P)
        if self.stream.t!=self.t:raise ValueError('ring clock mismatch')
        if not np.array_equal(F,p['F'],equal_nan=True) and sameP:
            # In case of benign planner feature changes, final frame is the
            # authoritative causal record; diagnostics quantify misalignment.
            self.count['preview_commit_mismatch']+=1
        O=issued_opportunity(actor,b,action,self.R)
        self.thermal.record(self.t,p['q'],O)
        self.count['committed_frames']+=1;self.count['physical_qualifying_rooms']+=int(p['allow'].sum())
        self.count.update(p['notes'])
        c=action['continuous_action'];actual=0;applied=np.zeros(self.R,bool)
        for k,v in p['patches'].items():
            if float(c[k])==float(v):
                actual+=1;applied[p['patch_rooms'][k]]=True
            else:self.count['downstream_patch_override']+=1
        self.latch[p['release']]=False
        ended=(self.pulse>0)&~applied
        self.latch|=ended
        self.count['pulse_starts']+=int((applied&(self.pulse==0)).sum())
        self.count['pulse_continuations']+=int((applied&(self.pulse>0)).sum())
        self.count['pulse_renewals_after_recovery']+=int((applied&(self.pulse==0)&(self.last_patch>=0)).sum())
        self.pulse=np.where(applied,self.pulse+1,0).astype(np.int16)
        self.last_patch[applied]=self.t
        self.latch|=self.pulse>=COAST
        self.count['pulse_cap_reached']+=int((self.pulse==COAST).sum())
        if np.any(self.pulse>COAST):raise AssertionError('overlapping pulse')
        if actual:
            # Final gateway action is what both observers and model see.
            hist=getattr(actor,'_v72_history',[])
            if not hist or not np.array_equal(hist[-1][0],action['continuous_action']) or not np.array_equal(hist[-1][1],action['discrete_action']):
                self.count['observer_command_mismatch']+=1
            r=actor.response
            exact_air=actor.AIR*O[:,0]
            if not np.allclose(exact_air[applied],r.pending[1][applied],rtol=2e-6,atol=2e-6):self.count['pending_air_mismatch']+=1
        self.count['applied_room_commands']+=actual;self.count['changed_steps']+=int(actual>0)
        self.last_diagnostic={'tick':int(self.clock),'time_index':self.t,'qualifying_rooms':int(p['allow'].sum()),
            'actual_patch_count':actual,'notes':dict(p['notes']),'patches':{str(k):float(v) for k,v in p['patches'].items()},'details':p['details'],
            'floor_donors':self.thermal.floor_donors,'recovery_donors':self.thermal.recovery_donors}
        # For evaluator parity, a copy of causal current prediction ONLY.
        self.last_prediction=p['S'].copy();self.last_features=F.copy();self.last_lead=p['lead'].copy()
        self.frames={};self.previews={};self.current=None

def floor_candidate(ctx,p,a,u,outside,current,lower,low,high,c,d,native,sl,flush_only):
    """Explicit dry-cooling floor candidate; native plant and rollback untouched."""
    if (flush_only or not a.ctx_now or a.ctx_empty or a.ctx_eod_off or a.holiday_mode or not a.mpc_enabled or
        getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or
        not getattr(a.baseline,'_v73_complete_mapping',False) or
        getattr(getattr(a,'_v77_history',None),'forecast',None) is not None or not d[u['run']] or np.any(native[2]!=0.)):
        p['notes']['context_veto']+=1;return native
    mask=p['allow'][sl].copy()
    if not mask.any():return native
    r=a.response;gain=r.gain[sl];sigma=r.sigma[sl];mem=r.memory[sl];idle=low-gain*lower
    lo,hi=map(float,a.baseline.comfort);n=len(current);vac=(low<lo-.5)&(high>hi+.5)
    if not np.any(~vac) or not np.isfinite(a.ctx_tank) or not 310.<=a.ctx_tank<=350.:p['notes']['state_veto']+=1;return native
    if any(a._emergency_risk(current,idle,~vac,lo,hi,True)):p['notes']['emergency_veto']+=1;return native
    if (not all(np.shape(x)==(n,) and np.isfinite(x).all() for x in (current,idle,gain,sigma,mem,low,high,r.last[sl],*native))
        or np.any(gain<=0.) or np.any(sigma<0.) or np.any(mem<0.) or np.any(mem>1.)):p['notes']['invalid_veto']+=1;return native
    ret=float(a.areas[id(u)]@current);lim=a._running_limits();dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    a0=np.asarray(native[0]);sat=295.+10.*float(np.float32(c[u['supply']]));rc=min(rmax,(1.+float(np.float32(c[u['recirc']])))*.5)
    peak=math.sqrt(max(0.,5.*(1.+float(np.float32(c[u['pressure']])))));d0=np.array([(1.+float(np.float32(c[z['damper']])))*.5 for z in u['zones']])
    supply=min(sat,rc*ret+(1.-rc)*outside)
    if (np.any(a0<=0.) or np.any(supply>current) or not np.allclose(a0,a.AIR*peak*d0,rtol=2e-6,atol=2e-6)
        or not np.allclose(native[1],a0*supply,rtol=2e-6,atol=2e-6)):p['notes']['physical_veto']+=1;return native
    mask &= d0>dmin+1.e-5
    if not mask.any():return native
    p['notes']['floor_proposed_rooms']+=int(mask.sum())
    lead=p['lead'][sl].copy()
    if ctx.mode in ('hybrid','strict','hybrid_cost'):
        mask,lead=ctx.thermal_gate(p,a,sl,mask,a0,sat,peak,dmin)
        if not mask.any():return native
    floor_cmd=np.float32(2.*dmin-1.)
    if (1.+float(floor_cmd))*.5<dmin:floor_cmd=np.nextafter(floor_cmd,np.float32(1.))
    floor_q=(1.+float(floor_cmd))*.5
    flow=np.where(mask,a.AIR*peak*floor_q,a0)
    if not np.any(flow<a0-1e-8):return native
    free=np.stack((idle-np.maximum(.02,sigma),idle+np.maximum(.02,sigma)))
    supply_c=np.minimum(sat,rc*np.array([ret-.25,ret+.25])+(1.-rc)*outside)
    def predict(ar):return (free+gain*ar*supply_c[:,None])/(1.+gain*ar)
    T0=predict(a0);T=predict(flow)
    cold0=np.maximum(0.,lo-T0);hot0=np.maximum(0.,T0-hi)
    if (not np.isfinite(T).all() or np.any(np.maximum(0.,lo-T)>cold0+1e-8) or np.any(T[:,mask]>hi+1.5)
        or np.any(np.maximum(0.,T[:,~mask]-hi)>hot0[:,~mask]+1e-8) or np.any(flow>a0+1e-8)):
        p['notes']['corner_safety_veto']+=1;return native
    mixed=rc*ret+(1.-rc)*outside
    coef=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)*peak*peak*(2.-rc)+max(0.,mixed-sat)/a.COOL_COP
    delta=float((flow-a0).sum()*coef)
    if not np.isfinite(delta) or delta>=0.:p['notes']['power_veto']+=1;return native
    # Compare modeled restoration energy to immediate saving for optional
    # cost-aware ablation. Native capacity/service remains the fallback.
    if ctx.mode=='hybrid_cost':
        q=p['q'];ql={k:(x[sl] if isinstance(x,np.ndarray) and x.shape==(ctx.R,) else x) for k,x in q.items()}
        xf,_,_,_,_,_=floor_rollout(ql,flow,np.full(n,supply))
        xn,_,_,_,_,_=floor_rollout(ql,a0,np.full(n,supply))
        # Relative extra sensible heat / actual learned thermal gain. A
        # five-minute kW equivalent; chiller plus native fan in same units.
        extra=np.maximum(0.,xf-xn)/gain/12.
        recovery_kwh=float((extra[mask]/a.COOL_COP).sum())
        saved_kwh=-delta*COAST/12.
        if not np.isfinite(recovery_kwh) or recovery_kwh>=saved_kwh:
            p['notes']['recovery_cost_veto']+=int(mask.sum());return native
    # All checks before mutation; shared commands and the native pending model
    # for untouched rooms remain bit-identical.
    for j,z in enumerate(u['zones']):
        if mask[j] and flow[j]<a0[j]-1e-8:
            ix=int(z['damper']);c[ix]=floor_cmd;p['patches'][ix]=float(floor_cmd);p['patch_rooms'][ix]=int(sl.start+j)
    p['details'].append({'ahu':int(a._ahu_index(u)),'rooms':int(mask.sum()),'delta_power_kw':delta,'max_predicted_hot_K':float(np.max(T-hi)),
                         'max_required_slots':int(np.max(lead[mask])+COAST)})
    return flow,np.where(mask,flow*supply,native[1]),native[2]
