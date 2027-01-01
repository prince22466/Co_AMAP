"""Research candidate bank: legal dry-only, local room/AHU service changes.
The selector consumes causal, dimensionless public forecasts. No true
occupancy, evaluator loss, archived action, room ID or absolute date.
All changes are returned to native feedback before its memory commit.
"""
import numpy as np
import math

# Each motif is a bounded intervention with common native recovery afterward.
MOTIFS={
 'light':(.35,.25,0.,0.,False),
 'medium':(.55,.50,0.,0.,False),
 'warm':(.50,.45,2.,0.,False),
 'warm4':(.55,.55,4.,0.,False),
 'reserve':(.35,.20,0.,.04,False),
 'local':(.70,.80,0.,0.,False),
 'off':(.35,.35,0.,0.,True),
 'equiv':(0.,0.,4.,0.,False),
}

def _features(a,u,out,x,F,g,sig,p,m,air,T0,S0,low,high):
    lo,hi=a.baseline.comfort;n=len(x);floor=a.AIR*.10
    # Room-wise distribution summaries normalize by group size and thermal
    # range. Relative hour, not a calendar date, distinguishes arrival/exit.
    h=float(a.ctx_hod);width=max(.5,hi-lo)
    phase=float(a.ctx_now)
    gap=np.asarray(getattr(a,'_r3_flow_gap',None),float)
    cc=np.asarray(getattr(a,'_r3_flow_count',None),float)
    sl=a.slices[id(u)]
    strong=((gap[sl]>=4)&(cc[sl]==0)) if gap.shape==cc.shape==(a.total_zones,) else np.zeros(n,bool)
    weighted=np.maximum(0.,air-floor)
    fp=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    future=fp[-1,sl] if fp.ndim==2 and fp.shape[1]==a.total_zones and np.isfinite(fp).all() else p
    values=[phase,float(a.ctx_soon),float(a.ctx_weekday),
        np.clip(h-a.baseline.morning,-4,18)/12,np.clip(a.baseline.evening-h,-4,18)/12,
        float(a.ctx_people/max(1,a.total_zones)),float((out-hi)/width),
        float(np.mean((x-hi)/width)),float(np.max((x-hi)/width)),float(np.std(x)/width),
        float(np.mean((F-x)/width)),float(np.max((F-x)/width)),
        float(np.mean(p)),float(np.mean(p<.25)),float(np.mean(p>.7)),
        float(np.mean(future-p)),float(np.mean(strong)),
        float(np.mean(m)),float(np.mean(sig)/width),float(np.mean(g)),
        float(np.mean(air)/a.AIR),float(np.mean(air<=floor*1.03)),
        float(np.sum(weighted*(1-p))/max(1.e-9,air.sum())),
        float(np.mean((T0-hi)/width)),float(np.max((T0-hi)/width)),
        float((hi-S0)/width),float(np.mean((high>hi+.5))),
        float(np.mean(np.maximum(0,F-hi)/np.maximum(g,1e-6))/a.AIR/max(1.,hi-S0)),float(n/a.total_zones)]
    return np.asarray(values,float)

def context(a,u,out,x,demand,lower,low,high,c,d,base,flush):
    sl=a.slices.get(id(u))
    if sl is None or flush or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled or not getattr(a.baseline,'_v73_complete_mapping',False):return None
    if not (a.ctx_now or a.ctx_soon) or not d[u['run']] or np.any(base[2]>1.e-9) or np.any(demand>1.e-8):return None
    lo,hi=a.baseline.comfort;r=a.response;g=r.gain[sl];m=r.memory[sl];sig=np.clip(r.sigma[sl],.003,.25);F=low-g*lower
    if not np.isfinite(np.r_[out,x,F,g,m,sig]).all() or np.any(g<=0) or out<lo or np.min(x)<lo+.03 or np.min(F)<lo+.03:return None
    active=~((low<lo-.5)&(high>hi+.5))
    if any(a._emergency_risk(x,F,active,lo,hi,a.ctx_now)):return None
    p=np.asarray(getattr(a,'_v83_pocc',None),float);mu=np.asarray(getattr(a,'_v83_count_forecast',None),float)
    if p.shape!=mu.shape or p.shape!=(a.total_zones,) or not np.isfinite(p).all() or not np.isfinite(mu).all():return None
    p=np.clip(p[sl],0,1);mu=np.maximum(mu[sl],0)
    # Opening uses the actual available causal multi-horizon occupancy prior.
    if not a.ctx_now:
        fp=np.asarray(getattr(a,'_v83_pocc_future',None),float)
        if fp.ndim==2 and fp.shape[1]==a.total_zones and np.isfinite(fp).all():
            p=np.maximum(p,np.max(fp[:,sl],axis=0))
        else:p=np.ones_like(p)*.5
    air=np.asarray(base[0],float);ret=float(a.areas[id(u)]@x)
    r0=(1+float(c[u['recirc']]))*.5;s0=295+10*float(c[u['supply']]);pk0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))));S0=min(s0,r0*ret+(1-r0)*out)
    if np.any(air<=0) or S0>np.min(x) or not np.allclose(base[1],air*S0,rtol=3e-6,atol=3e-6):return None
    T0=(F+g*air*S0)/(1+g*air)
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    cap=cv*a.AIR_RHO_CP
    f=_features(a,u,out,x,F,g,sig,p,m,air,T0,S0,low,high)
    if not np.isfinite(f).all() or cap<=0:return None
    return dict(sl=sl,F=F,g=g,m=m,sig=sig,p=p,mu=mu,air=air,ret=ret,r0=r0,s0=s0,pk0=pk0,S0=S0,T0=T0,lim=lim,pmin=pmin,dmin=dmin,rmax=rmax,cap=cap,features=f,active=active)

def candidate(a,u,out,x,lower,low,high,c,d,base,z,mode):
    if mode not in MOTIFS:return None
    threshold,slack,sat_add,reserve,off=MOTIFS[mode]
    F,g,m,sig,p,air,ret,r0,s0,pk0,S0,T0=(z[k]for k in ('F','g','m','sig','p','air','ret','r0','s0','pk0','S0','T0'))
    lo,hi=a.baseline.comfort;cap=z['cap'];n=len(x);rmax=z['rmax'];pmin=z['pmin'];dmin=z['dmin']
    # Select a room by its current relative occupancy evidence, not identity.
    # Bounded by conservative recovery at equal available flow among rooms.
    maxar=min(a.AIR*1.6,cap/n);cold=min(285.,rmax*ret+(1-rmax)*out)
    recover=(F+g*maxar*cold)/(1+g*maxar)
    ability=np.maximum(0.,hi-recover)
    strength=np.clip((threshold-p)/max(threshold,1.e-8),0,1)
    if not a.ctx_now:
        # Opening relaxation is limited until a real prior is established;
        # less service can be paid back at the next legal command.
        slack=min(slack,.24)
    robust=np.maximum(.015,1.15*sig)
    delta=np.minimum(slack*strength,.55*ability)
    # Low estimated occupancy receives limited extra headroom; any native
    # already-authorized warmer temperature remains but is not increased
    # without forecast support.
    maxhot=np.maximum(T0,hi+delta-robust)
    maxhot=np.where(z['active'],maxhot,np.maximum(T0,np.minimum(high,hi+delta)))
    # Physically preserve nonreleased native service, optionally redistribute
    # a small amount into likely occupied rooms as a reserve experiment.
    target=np.maximum(T0,np.minimum(maxhot,F))
    if reserve>0:target=np.where(p>.65,np.maximum(lo+.10,T0-reserve),target)
    q=np.maximum(0.,(F-target)/g)
    # A warm supply can avoid forced cooling at each minimum damper; inverse
    # service recalculates flow and shared pressure for exactly retained load.
    svals=[s0] if sat_add==0 else sorted(set([s0,min(305.,s0+sat_add),min(305.,s0+sat_add/2),float(np.clip(np.min(np.where(q>1e-8,target-q/(a.AIR*pmin),np.inf)),285.,305.))]))
    rrvals=[r0,rmax]+([0.]if out<ret-.5 else [])
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    def energy(s,r,pk,ar):return float(ar.sum()*(fan*pk*pk*(2-r)+max(0.,r*ret+(1-r)*out-s)/a.COOL_COP))
    e0=energy(s0,r0,pk0,air)
    best=None;cost=math.inf
    if off:
        # Bounded single-step coast even before opening, only if physical
        # model admits robust comfort and a recoverable next interval.
        y=F+robust;y2=F+m*(y-x)+robust
        back=(y2+g*maxar*cold)/(1+g*maxar)
        if np.all(y<maxhot+robust*.25) and np.all(back<=hi+.03) and np.all(y>lo+.03):
            return dict(off=True,air=np.zeros_like(air),S=0.,proxy_saving=e0)
        return None
    for s in svals:
      for r in sorted(set(rrvals)):
        S=min(s,r*ret+(1-r)*out)
        if S>=np.min(x) or np.any((q>1.e-8)&(target<=S+.02)):continue
        ar=q/np.maximum(target-S,.05)
        # Native helper quantizes, maintains legal floor, cap, target and dry valve.
        row=_v82_quant_row(a,ar,s,r,low,lower,ret,out,z['lim'],cap,'motif')
        if row is None:continue
        ss,rr,pp,dd,aa,vv,_=row;su=min(ss,rr*ret+(1-rr)*out)
        T=(F+g*aa*su)/(1+g*aa)
        hot=(F+robust+g*aa*min(ss,rr*(ret+.1)+(1-rr)*out))/(1+g*aa)
        nativehot=(F+robust+g*air*min(s0,r0*(ret+.1)+(1-r0)*out))/(1+g*air)
        if np.any(hot>np.maximum(nativehot,maxhot+robust*.35)+1e-6) or np.min(T)<min(lo,np.min(T0))-1e-6:continue
        debt=np.maximum(0.,T-T0)
        # Future recovery after the common native continuation is an
        # explicit guard, not a score based on actual future values.
        f2=F+m*(hot-x);b1=(f2+g*maxar*cold)/(1+g*maxar)
        if np.any((debt>.005)&(b1>np.maximum(hi+.03,nativehot))):continue
        en=energy(ss,rr,pp,aa)
        if en>=e0*(1.-.001) and mode!='reserve':continue
        if mode=='reserve' and en>e0*1.04:continue
        # Local predicted thermal debt, not used as a claim about actual loss.
        risk=float(np.sum((p+.05)*debt/np.maximum(g,1.e-6)))
        obj=en+.10*risk
        if obj<cost:
            cost=obj;best=dict(off=False,air=aa,S=su,sat=ss,recirc=rr,peak=pp,dampers=dd,proxy_saving=e0-en)
    return best

def emit(row,a,u,c,d,base):
    if row is None:return base
    if row['off']:
        d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
        for r in u['zones']:c[r['damper']]=-1.
    else:
        d[u['run']]=1;c[u['pressure']]=np.clip(.2*row['peak']**2-1,-1,1);c[u['supply']]=(row['sat']-295)/10;c[u['recirc']]=2*row['recirc']-1
        for r,v in zip(u['zones'],row['dampers']):c[r['damper']]=2*v-1
    ar=row['air'];return ar,ar*row['S'],np.zeros_like(base[2])

# Runtime interface: research runner chooses a mode for an AHU index only
# during a bounded branch. The deployed selector uses features, never index.
BRANCH_CONTROL={'mode':None,'unit':None,'record':None,'selector':None}
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._branch_latch={}
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        bc=BRANCH_CONTROL
        if bc['mode'] is None and bc['record'] is None and bc['selector'] is None:return result
        try:
            z=context(self,unit,outside,current,demand,lower,low,high,continuous,discrete,result,flush_only)
            if z is None:return result
            uid=self._ahu_index(unit)
            mode=bc['mode'] if bc['unit'] is None or uid==bc['unit'] else None
            if bc['record'] is not None:bc['record'][uid]=z['features'].tolist()
            if bc['selector'] is not None:
                tick=int(getattr(self,'_v72_call_tick',-1))
                if tick<0:return result
                if not hasattr(self,'_branch_latch'):self._branch_latch={}
                state=self._branch_latch.get(uid)
                if state is not None:
                    dt=(tick-state[0])%2016
                    if dt<state[2]:mode=state[1]
                    elif dt<bc['selector'].cooldown:mode=None
                    else:state=None
                if state is None:
                    choice=bc['selector'].choose(z['features'])
                    if choice is not None:
                        mode,K=choice;self._branch_latch[uid]=(tick,mode,int(K))
                    else:mode=None
            if mode is None:return result
            row=candidate(self,unit,outside,current,lower,low,high,continuous,discrete,result,z,mode)
            if row is None:return result
            V82_COUNTER['branch_selected_'+mode]+=1
            return emit(row,self,unit,continuous,discrete,result)
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):
            V82_COUNTER['branch_error']+=1
            return result
