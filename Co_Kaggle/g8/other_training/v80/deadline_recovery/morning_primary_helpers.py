"""Private dry-cooling opening plan; no hidden observations or score inputs.

Compare the same first action alternatives with a common constant-flow
continuation calculated from room gains, memory, drift, equipment limits
and the earliest supported opening deadline. Shadow only by default.
"""
import numpy as np
import math

V80_MORNING_ENABLED = False
V80_MORNING_AUDIT = None

def _morning_note(reason, **kw):
    hook=globals().get('V80_MORNING_AUDIT')
    if callable(hook): hook(reason,kw)

def _morning_project(a, air, pmin, dmin, cap):
    """Quantize actual pressure/damper commands, preserving requested minima."""
    if not np.any(air>1e-10):
        return (False,pmin,np.zeros_like(air),np.zeros_like(air))
    peak=max(pmin,float(np.max(air))/a.AIR)
    if peak>1.60: return None
    p32=np.float32(.2*peak**2-1.)
    p=math.sqrt(max(0.,5.*(1+float(p32))))
    if p<peak: p32=np.nextafter(p32,np.float32(np.inf));p=math.sqrt(max(0.,5.*(1+float(p32))))
    d=np.maximum(dmin,air/(a.AIR*p))
    if np.any(d>1.):return None
    d32=(2*d-1).astype(np.float32)
    d_actual=(1+d32.astype(float))*.5
    d32[d_actual<d]=np.nextafter(d32[d_actual<d],np.float32(np.inf))
    d=(1+d32.astype(float))*.5
    actual=a.AIR*p*d
    if np.any(d>1.) or p>1.60+1e-7 or actual.sum()>cap:return None
    return True,p,d,actual

def _morning_predict(x,f,g,m,air,supply,steps):
    for _ in range(steps):
        t=(f+g*air*supply)/(1.+g*air)
        f=f+m*(t-x);x=t
    return x,f

def _morning_constant(a,x,f,g,m,sc,sh,L,U,steps,pmin,dmin,cap):
    # Find componentwise minimum constant air for the warm corner's deadline.
    lo=np.zeros_like(g);hi=np.full_like(g,a.AIR*1.60)
    if np.any(_morning_predict(x[1],f[1],g,m,hi,sh,steps)[0]>U):return None
    for _ in range(15):
        mid=(lo+hi)*.5
        over=_morning_predict(x[1],f[1],g,m,mid,sh,steps)[0]>U
        lo=np.where(over,mid,lo);hi=np.where(over,hi,mid)
    # Exact zero demand remains OFF, rather than a spurious tiny positive flow.
    coast=_morning_predict(x[1],f[1],g,m,np.zeros_like(g),sh,steps)[0]
    row=_morning_project(a,np.where(coast<=U,0.,hi),pmin,dmin,cap)
    if row is None:return None
    _,_,_,air=row
    for j,S in enumerate((sc,sh)):
        T,F=x[j].copy(),f[j].copy()
        for _ in range(steps):
            T,F=_morning_predict(T,F,g,m,air,S,1)
            if np.any(T<L-2e-6):return None
        if np.any(T>U+2e-6):return None
    return row

def _morning_plan(a, current,idle,g,m,weights, outside,lo,hi,margin,deadline,
                  native_sat,native_rec,native_peak,native_d,native_air, w_elec,pmin,dmin,rcap,cap,bias=None,allow_defer=True):
    """Forecast alternatives: native now, minimum uniform service, defer one.
    Constant observed weather, native drift/memory corners. All room deadlines
    share the conservative first-building-arrival deadline. No vacancy inferred.
    """
    L=lo+margin;U=hi-margin-(0. if bias is None else bias)
    if deadline<2 or deadline>12 or np.any(L>=U):return None,'deadline'
    if np.any(idle-.02<L):return None,'cold_risk'
    X=np.stack([current,current]);F=np.stack([idle-.02,idle+.02])
    # Conservative supply range across the entire recovery path. Room model
    # supplies are upper bounded by the current/comfort envelope.
    ret_c=min(float(weights@current),float(weights@L))-.25
    coast_x=current.copy();coast_f=idle+.02
    ret_h=max(float(weights@current),float(weights@U))
    for _ in range(deadline):
        coast_x,coast_f=_morning_predict(coast_x,coast_f,g,m,np.zeros_like(g),0.,1)
        ret_h=max(ret_h,float(weights@coast_x))
    ret_h+=.25
    def supply(s,r):return min(s,r*ret_c+(1-r)*outside),min(s,r*ret_h+(1-r)*outside)
    def step_cost(x, row,sat,r,w):
        on,p,_,air=row
        if not on:return 0.
        mixed=r*float(weights@x)+(1-r)*outside
        return float(w)*float(air.sum())*(200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)*p*p*(2-r)+max(0.,mixed-sat)/a.COOL_COP)
    def eval_seq(first,sat,r,tail_sat,tail_r):
        sc,sh=supply(sat,r);tc,th=supply(tail_sat,tail_r)
        x,f=_morning_predict(X,F,g,m,first[3],np.array([sc,sh])[:,None],1)
        if np.any(x<L-2e-6):return None
        tail=_morning_constant(a,x,f,g,m,tc,th,L,U,deadline-1,pmin,dmin,cap)
        if tail is None:return None
        cost=step_cost(current,first,sat,r,w_elec[0])
        for h in range(1,deadline):
            cost+=step_cost(x[1],tail,tail_sat,tail_r,w_elec[h])
            x,f=_morning_predict(x,f,g,m,tail[3],np.array([tc,th])[:,None],1)
        return (cost,float(np.max(x[1]-U)),first,sat,r,tail)
    nr=(True,native_peak,native_d,native_air)
    pairs=[]
    for s,r in ((native_sat,native_rec),(native_sat,0.),(native_sat,rcap)):
        r=(1+float(np.float32(2*r-1)))*.5
        if r>rcap+1e-8:continue
        if (s,r) not in pairs:pairs.append((s,r))
    ref=[q for s,r in pairs if (q:=eval_seq(nr,native_sat,native_rec,s,r)) is not None]
    if not ref:return None,'native_unqualified'
    ref=min(ref,key=lambda q:q[0])
    options=[]
    for s,r in pairs:
        sc,sh=supply(s,r)
        row=_morning_constant(a,X,F,g,m,sc,sh,L,U,deadline,pmin,dmin,cap)
        if row is not None:
            v=eval_seq(row,s,r,s,r)
            if v is not None:options.append(('uniform',v))
        off=(False,pmin,np.zeros_like(g),np.zeros_like(g))
        v=eval_seq(off,305.,rcap,s,r)
        if allow_defer and v is not None:options.append(('defer',v))
    if not options:return None,'no_alternative'
    name,best=min(options,key=lambda q:q[1][0])
    # Require the established native gain hurdle and nonnegative cost.
    if not (0<=best[0]<ref[0]*(1.-a.min_gain_frac)-1e-8):return None,'gain'
    return (name,best,ref),'qualified'


def _morning_primary(actor,unit,outside,current,idle,gain,mem,low,high,real_low,real_high,
                     demand,lower,vacant,safe_margin,run0,sat0,recirc0,peak0,dampers,air0,valve0,best_idx,
                     costs,forecast_risk):
    """Same native menu and emergency path, before the existing V77 overlay."""
    if actor.ctx_now or not actor.ctx_soon:return None
    if actor.ctx_people!=0. or actor.ctx_empty or actor.ctx_eod_off or actor.holiday_mode or not actor.mpc_enabled:
        _morning_note('context_veto');return None
    if getattr(actor,'_v73_planner_blocked',True) or getattr(actor,'_dayrx_failed',False) or not getattr(actor.baseline,'_v73_complete_mapping',False):
        _morning_note('planner_veto');return None
    if forecast_risk or not np.isfinite(costs[best_idx]):
        _morning_note('native_safety_veto');return None
    if not run0[best_idx]:
        _morning_note('already_off');return None
    if np.any(demand>0.) or np.any(valve0[best_idx]>0.):
        _morning_note('mixed_veto');return None
    sl=actor.slices[id(unit)]
    h=getattr(actor,'_v77_history',None)
    sig=actor.response.sigma[sl]
    if (not all(np.isfinite(q).all() for q in (gain,mem,sig,current,idle))
        or np.any(gain<=0.) or np.any(mem<0.) or np.any(mem>=1.) or np.any(sig<0.)):
        _morning_note('invalid');return None
    slot=round(actor.ctx_hod*12)
    deadline=round(actor.baseline.morning*12)
    if h is not None:
        for day in h.days[int(not actor.ctx_weekday)]:
            deadline=min(deadline,int(day['slot'])-1)
    steps=deadline-slot
    if steps<2 or steps>12:
        _morning_note('deadline',steps=steps);return None
    limit=actor._running_limits();pmin=limit.min_peak if limit else 1.;dmin=limit.min_damper if limit else .1;rcap=min(.7,limit.max_recirc if limit else .7)
    cap=actor.MAX_FLOW_M3_S
    if actor.adaptive_hvac and actor.hvac_id is not None:cap=actor.hvac_id.get_ahu_max_flow(actor._ahu_index(unit),emergency=False)
    cap*=actor.AIR_RHO_CP
    d=np.asarray(dampers[best_idx]);peak=float(peak0[best_idx])
    sat=float(sat0[best_idx]);r=float(recirc0[best_idx])
    w=actor.areas[id(unit)]
    projection=_morning_project(actor,np.asarray(air0[best_idx]),pmin,dmin,cap)
    if projection is None:_morning_note('native_projection');return None
    _,pp,dd,aa=projection
    if not np.allclose(aa,air0[best_idx],rtol=2e-6,atol=2e-6):
        _morning_note('native_projection');return None
    # Keep the native original V77 correction, and protect the modeled
    # deadline with its positive rebound envelope instead of deleting it.
    forecast=getattr(h,'forecast',None)
    bias=np.max(forecast[:,sl],axis=0) if forecast is not None else np.zeros_like(gain)
    slots=(slot+np.arange(1,steps+1))%288
    elec,_=actor._elec_gas_weights(slots//12,actor.ctx_weekday)
    rule,why=_morning_plan(actor,current,idle,gain,mem,w,outside,real_low,real_high,safe_margin,
                            steps,sat,r,pp,dd,aa,elec,pmin,dmin,rcap,cap,bias=bias,allow_defer=forecast is None)
    if rule is None:_morning_note(why,steps=steps,rebound=forecast is not None);return None
    name,best,ref=rule;c,dev,row,s,r,_=best;on,p,d,air=row
    _morning_note('qualified',kind=name,steps=steps,base_cost=ref[0],new_cost=c,base_deadline_margin=ref[1],new_deadline_margin=dev,
                 native_air=float(aa.sum()),new_air=float(air.sum()),native_sat=sat,new_sat=s,rebound=forecast is not None)
    return bool(on),s,r,p,d,air,np.zeros_like(air),'v80_morning_'+name

