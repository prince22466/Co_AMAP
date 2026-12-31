"""Experimental V82 attempt_2: deadline holding cost, convex opening risk
and end-of-shift LP. Exact frozen V81 plant/controller, adaptive public state.
No hidden occupancy, simulator scores or archived readings reach inference.
"""
from scipy.optimize import linprog as _a2_linprog
from _g8v81_adaptive_round4_lp_thermal import eval_plan as _a2_eval_plan

V82_A2_MODE = "combined"
V82_A2_LATE_SCALE = .8
V82_A2_CLOSING_HOURS = 1.0

def _a2_late_enabled():
    return V82_A2_MODE in ('late','combined','late_strong','late_risk','late_known','late_known_risk','history_late')
def _a2_risk_enabled():
    return V82_A2_MODE in ('risk','combined','late_risk','risk_balanced','late_known_risk','history_risk','history_late')
def _a2_close_enabled():
    return V82_A2_MODE in ('close','combined','close_wide','close_direct','close_adaptive','close_guard','close_guard_wide','close_guard_direct','close_guard_norisk','close_guard_cap')

def _a2_hold_cost(A,g,m,cur,out,we,n_pre,COP):
    """Price pre-opening temperature reserve lost to passive conduction.

    T = Z+Aq. Extra hold cost sum_k chi_k * (Z_k-T_k).
    chi = tariff/COP * (1-m)/g * outdoor heat-gradient factor.
    The longer reserve is held the more terms it accrues. Earlier weights
    increase linearly with time remaining (convex timing preference).
    This is a conservative proxy, not a second actual meter.
    """
    H=len(we);n=len(g);coeff=np.zeros(H*n)
    if n_pre<=0 or COP<=0 or not np.isfinite(np.r_[g,m,cur,out,we]).all() or np.any(g<=0):
        return coeff
    grad=np.clip((out-cur)/4.,0.,1.5)
    leak=np.clip(1.-m,0.,.35)/g
    shape=(1.+np.arange(n_pre,0,-1)/max(1,n_pre))[:,None]
    rate=np.zeros((H,n))
    scale=2.0 if V82_A2_MODE=='late_strong' else V82_A2_LATE_SCALE
    rate[:n_pre]=scale*we[:n_pre,None]*grad[None,:]*leak[None,:]*shape/COP
    coeff=-A.T@rate.ravel()
    return np.maximum(0.,coeff)

def _a2_risk_pieces():
    # Alternative shallow near-edge slope with rapidly increasing tail cost.
    if V82_A2_MODE in ('risk_balanced','late_known_risk','history_risk','history_late'):
        return ((.6,0.),(3.,.288),(9.,2.088),(25.,10.088))
    return ((1.,0.),(4.,.30),(10.,2.10),(25.,9.60))

def _a2_phi(d,risk):
    # Convex continuous piecewise linear high-side penalty. The cold side
    # remains a hard physical bound. Increasing slopes before 0.65K hard cap.
    d=np.asarray(d,float)
    if not risk:return np.maximum(0.,d)
    return np.maximum.reduce([np.zeros_like(d),*[slope*d-intercept for slope,intercept in _a2_risk_pieces()]])

def _a2_solve(z,A,pat,S,R,peak,area,out,cur,we,fan,COP,air_cap,AIR,dmin,upper,lower,
              first_q=None,terminal_extra=None,objective='energy',q_anchor=None,
              soft_hi=None,soft_weight=None,soft_sigma=None,hold=None,risk=False):
    """Single exact linear program; two hot-uncertainty epigraphs.

    Retains native per-step pressure/airflow and terminal constraints.
    Incremental holding cost is linear; hot-risk epigraph is convex.
    """
    H,n=z.shape;N=H*n;mflat=np.asarray(pat,bool).repeat(n);Z=z.ravel();I=np.eye(N)
    L=np.asarray(lower,float).ravel();U=np.asarray(upper,float).ravel();Sx=np.repeat(S,n)
    mn=AIR*peak*dmin;mx=AIR*peak;loair=np.repeat(mn,n);hiair=np.repeat(mx,n);ix=np.flatnonzero(mflat)
    W=np.zeros(N) if soft_weight is None else np.asarray(soft_weight,float).ravel()
    si=np.flatnonzero(W>0);K=len(si)
    sh=np.asarray(soft_hi,float).ravel() if soft_hi is not None else U
    sg=np.asarray(soft_sigma,float).ravel() if soft_sigma is not None else np.zeros(N)
    mats=[A,-A,(I-hiair[:,None]*A)[ix],(-I+loair[:,None]*A)[ix]]
    vals=[U-Z,Z-L,(hiair*(Z-Sx))[ix],(-loair*(Z-Sx))[ix]]
    capmat=np.zeros((H,N));lowtemp=np.asarray(lower,float)
    for t in range(H):
        if pat[t]:capmat[t,t*n:(t+1)*n]=1/np.maximum(lowtemp[t]-S[t],.2)
    mats.append(capmat[pat]);vals.append(np.full(pat.sum(),air_cap))
    if terminal_extra is not None:
        mat,b=terminal_extra;mats.append(mat);vals.append(b)
    M=np.vstack(mats);v=np.concatenate(vals)
    if K:
        M=np.hstack([M,np.zeros((M.shape[0],2*K))]);eye=np.eye(K);zero=np.zeros((K,K))
        pieces=_a2_risk_pieces() if risk else ((1.,0.),)
        for slope,intercept in pieces:
            M=np.vstack([M,np.hstack([slope*A[si],-eye,zero]),np.hstack([slope*A[si],zero,-eye])])
            v=np.r_[v,slope*(sh[si]-Z[si])+intercept,slope*(sh[si]-sg[si]-Z[si])+intercept]
    if first_q is not None:
        if np.any(np.asarray(first_q)<-1e-7):return None
        fixed=[(max(0.,float(q)),max(0.,float(q))) for q in first_q]
    else:fixed=[]
    bounds=fixed+[(0.,None)if mflat[i] else (0.,0.) for i in range(len(fixed),N)]+[(0.,None)]*(2*K)
    if q_anchor is None:
        target=np.minimum(np.asarray(upper),sh.reshape(H,n)) if K else np.asarray(upper)
    else:target=np.asarray(q_anchor)
    ret=np.r_[float(cur@area),target[:-1]@area];mix=R*ret+(1-R)*out;supply=np.minimum(S,mix)
    per_air=we*(fan*peak*peak*(2-R)+np.maximum(0.,mix-S)/COP)
    cost=(per_air[:,None]/np.maximum(target-supply[:,None],.2)).ravel()
    if objective=='thermal':cost=np.repeat(we,n)
    hc=np.zeros(N) if hold is None else np.asarray(hold,float)
    if hc.shape!=(N,) or not np.isfinite(hc).all() or np.any(hc<0.):return None
    cost=cost+hc
    if K:cost=np.r_[cost,.5*W[si],.5*W[si]]
    try:r=_a2_linprog(cost,A_ub=M,b_ub=v,bounds=bounds,method='highs-ds',options={'maxiter':350})
    except (ValueError,TypeError,ArithmeticError):return None
    if not r.success or not np.isfinite(r.x).all():return None
    q=r.x[:N].reshape(H,n)
    e=_a2_eval_plan(z,A,q,S,R,peak,pat,area,out,cur,we,fan,COP,air_cap,mn,mx,upper,lower)
    if not e['valid']:return None
    T=e['temperature'].ravel()
    dis=float(np.dot(W,.5*_a2_phi(T-sh,risk)+.5*_a2_phi(T+sg-sh,risk)))
    holding=float(np.dot(hc,q.ravel()))
    e['energy_cost']=e['cost'];e['comfort_cost']=dis;e['holding_cost']=holding
    e['cost']+=dis+holding
    e.update(pattern=np.asarray(pat,bool).copy(),sat=np.asarray(S).copy(),recirc=np.asarray(R).copy(),pressure=np.asarray(peak).copy(),linear_cost=float(r.fun))
    return e

def _a2_coast_resource_guard(ar0,q0,s0,r0,p0,ar,q,s,r,p,ret,out,fan,COP):
    vals=np.r_[ar0,q0,s0,r0,p0,ar,q,s,r,p,ret,out,fan,COP]
    if not np.isfinite(vals).all() or COP<=0 or fan<0:return False
    def cost(air,sat,recirc,peak):
        return float(np.sum(air))*(fan*peak*peak*(2-recirc)+max(0.,recirc*ret+(1-recirc)*out-sat)/COP)
    return cost(ar,s,r,p)<cost(ar0,s0,r0,p0)*.999 and np.sum(q)<np.sum(q0)-1.e-5

def _a2_close(a,u,out,current,demand,lower,low,high,c,d,base,flush):
    """End-of-shift joint room service with a physical final-state guard.

    Real comfort band for every room; only native-admitted vacancy may
    retain a wider native temperature. Reduce margin as closure approaches.
    Reference fixes V81 first action, future menu identical. Forecast
    terminal/recovery debt prevents free energy at the last callback.
    """
    C=V82_COUNTER;sl=a.slices.get(id(u))
    if (sl is None or flush or not a.ctx_now or a.ctx_eod_off or a.ctx_empty or a.holiday_mode
        or not a.mpc_enabled or getattr(a,'_v73_planner_blocked',True)
        or getattr(a,'_dayrx_failed',False) or not getattr(a.baseline,'_v73_complete_mapping',False)
        or not d[u['run']] or np.any(base[2]>0.) or np.any(demand>1.e-8)):
        return base
    N=int(round((a.baseline.evening-a.ctx_hod)*12))
    adaptive=V82_A2_MODE in ('close_adaptive','close_guard','close_guard_wide','close_guard_direct','close_guard_norisk','close_guard_cap')
    guarded=V82_A2_MODE in ('close_guard','close_guard_wide','close_guard_direct','close_guard_norisk','close_guard_cap')
    if guarded and getattr(a,'_r3_phase',None)!='close':return base
    if not 1<=N<=int(V82_A2_CLOSING_HOURS*12):
        if not (adaptive and 1<=N<=36 and getattr(a,'_r3_phase',None)=='close'):return base
    lo,hi=a.baseline.comfort;r=a.response;g=r.gain[sl];m=r.memory[sl];sig=np.clip(r.sigma[sl],.003,.25)
    F=low-g*lower;n=len(current);x=np.asarray(current,float)
    if not np.isfinite(np.r_[out,x,F,g,m,sig]).all() or np.any(g<=0) or np.any((m<0)|(m>=1)) or np.any(x<lo+.03) or np.any(F<lo+.03):return base
    vac=(low<lo-.5)&(high>hi+.5)
    if any(a._emergency_risk(x,F,~vac,lo,hi,True)):return base
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];ret=float(area@x);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))));ar0=np.asarray(base[0],float)
    S0=min(s0,r0*ret+(1-r0)*out)
    if (np.any(ar0<=0) or not np.allclose(base[1],ar0*S0,rtol=2e-6,atol=2e-6)
        or min(rmax*lo+(1-rmax)*out,r0*lo+(1-r0)*out)<max(285.,s0)+.1):return base
    H=min(8,N);Z,A=native_model(x,F,g,m,H);B=np.diag(g)
    q0,T0=q_from_flow(Z[0],B,ar0,S0)
    if np.any(q0<0.) or not np.isfinite(np.r_[q0,T0]).all():return base
    C['a2_close_eligible']+=1
    # Adaptive uncertainty margin narrows toward the expected end, not to
    # zero when model uncertainty is high. Native-vacancy band isn't newly
    # invented by this experiment. Soft risk only if forecast is valid.
    remaining=N-np.arange(H)
    margin=np.maximum(.008,np.minimum(.095,sig[None,:]*(.25+.75*np.minimum(1,remaining[:,None]/8.))))
    U=np.broadcast_to(np.where(vac,np.minimum(high,np.maximum(hi,T0)),hi),(H,n)).copy()-margin
    L=np.full((H,n),lo)+.025
    confirmed=np.zeros(n,bool);W=None;soft_hi=None;soft_sigma=None
    if adaptive:
        P=np.asarray(getattr(a,'_v83_pocc',None),float);M=np.asarray(getattr(a,'_v83_count_forecast',None),float)
        gg=np.asarray(getattr(a,'_r3_flow_gap',None),float);cc=np.asarray(getattr(a,'_r3_flow_count',None),float);hp=np.asarray(getattr(a,'_r3_heat_prob',None),float)
        if P.shape!=(a.total_zones,) or M.shape!=P.shape or not np.isfinite(P).all() or not np.isfinite(M).all() or M.sum()<=0:return base
        if gg.shape==P.shape and cc.shape==P.shape and hp.shape==P.shape and getattr(a,'_r3_phase',None)=='close':
            confirmed=(P[sl]<=.10)&(cc[sl]==0)&(gg[sl]>=8.)&(hp[sl]<.40)
        # Native recovery capacity, capped and evaluated independently of
        # occupancy inference. Mild soft slack only for corroborated vacant
        # zones; all other rooms retain their actual comfort ceiling.
        cold=min(285.,rmax*ret+(1-rmax)*out);rec_air=min(a.AIR*1.6,cap/n)
        recovered=(F+g*rec_air*cold)/(1+g*rec_air)
        slack=np.minimum(.30,.5*np.maximum(0.,hi-recovered))*(1-P[sl])
        U=np.where(confirmed[None,:],np.maximum(U,hi+slack[None,:]-margin),U)
        mu=np.maximum(M,0.)
        # Use the causal 55–60 minute count distribution, conditioned
        # on no future totals. Interpolate only toward a supported
        # declining building profile; keep half the current expected
        # demand as an uncertainty floor.
        future=mu.copy();pred=getattr(a,'_v72_prediction',{})
        cp=pred.get('count_prediction',{}) if isinstance(pred,dict) else {}
        fp=cp.get('future_60min',{}) if isinstance(cp,dict) else {}
        if isinstance(fp,dict) and fp.get('supported') and tuple(fp.get('interval_minutes',()))==(55,60) and fp.get('conditioned_on_future_total') is False:
            dist=np.asarray(fp.get('distribution'),float)
            if (dist.ndim==2 and dist.shape[0]==a.total_zones and np.isfinite(dist).all()
                and np.all(dist>=0.) and np.allclose(dist.sum(1),1.,atol=2e-6)):
                fp_mu=dist@np.arange(dist.shape[1])
                if fp_mu.sum()<mu.sum():
                    future=.5*mu+.5*fp_mu
                    C['a2_close_forecast_supported']+=1
                # A forecasted re-opening cannot be relaxed by current
                # vacancy evidence, even near the building's closing time.
                reopens=(1.-dist[sl,0])>.15
                U[:,confirmed&reopens]=np.minimum(U[:,confirmed&reopens],np.maximum(hi-margin[:,confirmed&reopens],T0[confirmed&reopens][None,:]))
        W=np.empty((H,n))
        for t in range(H):
            frac=min(1.,(t+1)/12.)
            v=(1-frac)*mu+frac*future+.10
            W[t]=v[sl]/v.sum()*(.6/5.)
        soft_hi=np.full((H,n),hi)
        soft_sigma=np.broadcast_to(np.minimum(sig,.12),(H,n)).copy()
        C['a2_close_confirmed_rooms']+=int(confirmed.sum())
    # Preserve native already-hot/ cold current first prediction as reference.
    U[0]=np.maximum(U[0],T0+1.e-7);L[0]=np.minimum(L[0],T0-1.e-7)
    if np.any(U<L):return base
    slots=(int(round(a.ctx_hod*12))+np.arange(1,H+1))%288
    we,_=a._elec_gas_weights(slots//12,a.ctx_weekday)
    # opt over same future run patterns; no broad shutdown beyond band.
    tt=np.arange(H)
    pats=[np.ones(H,bool)]
    for k in (H-1,H-2):
        if k>=1:pats.append(tt<k)
    def solve(pat,fix,term=None):
        S=np.full(H,285.);R=np.full(H,rmax);P=np.full(H,pmin)
        if fix:
            if not pat[0]:return None
            S[0]=s0;R[0]=r0;P[0]=p0
        elif V82_A2_MODE=='close_guard_cap':
            # Generate a room-only first-action coasting candidate directly,
            # instead of solving unconstrained then rejecting current spend.
            S[0]=s0;R[0]=r0;P[0]=p0
            service=np.zeros(H*n);service[:n]=1.
            cap_now=float(np.sum(q0))*.995
            assert term is not None
            term=(np.vstack([term[0],service]),np.r_[term[1],cap_now])
        C['a2_close_lp']+=1
        return _a2_solve(Z,A,pat,S,R,P,area,out,x,we,fan,a.COOL_COP,cap,a.AIR,dmin,U,L,first_q=q0 if fix else None,terminal_extra=term,soft_hi=soft_hi,soft_weight=W,soft_sigma=soft_sigma,risk=adaptive and V82_A2_MODE!='close_guard_norisk')
    refs=[v for pat in pats if (v:=solve(pat,True)) is not None]
    if not refs:C['a2_close_no_ref']+=1;return base
    ref=min(refs,key=lambda v:v['cost'])
    # Do not discard heat debt merely because the occupied period ends.
    # Limit additional post-horizon warming versus matched first-action
    # reference, allowing a small closure-specific bounded thermal reserve.
    tol=.03 if H<N else (.12 if V82_A2_MODE=='close_wide' else .06)
    M=post_model(n,H,[1,3,12],g=g,m=m);mat=np.vstack([A[-n:],M])
    terms=np.tile(np.where(confirmed,.20,tol),4) if adaptive else tol
    if guarded and V82_A2_MODE in ('close_guard_wide','close_guard_direct','close_guard_norisk','close_guard_cap') and H>=N:
        # Closure-specific bounded additional thermal debt: 0.15 K for any
        # room and 0.25 K only for corroborated vacant rooms. Still compare
        # one, three and twelve-step recovery plus end-of-horizon state.
        terms=np.tile(np.where(confirmed,.25,.15),4)

    term=(mat,mat@ref['q'].ravel()+terms)
    opts=[v for pat in pats if (v:=solve(pat,False,term)) is not None]
    if not opts:return base
    selected=None
    for opt in sorted(opts,key=lambda v:v['cost']):
        gain=ref['cost']-opt['cost']
        if V82_A2_MODE not in ('close_direct','close_guard_direct') and gain<=max(1e-8,ref['cost']*.002):break
        if not opt['pattern'][0]:continue
        rr=float(opt['recirc'][0]);s=float(opt['sat'][0]);p=float(opt['pressure'][0])
        row=_v82_quant_row(a,opt['air'][0],s,rr,np.full(n,lo),np.full(n,-1.e6),ret,out,lim,cap,'a2_close',requested_pressure=p)
        if row is None:continue
        ss,rr,p,dm,ar,vl,name=row;S=min(ss,rr*ret+(1-rr)*out)
        qn,Tn=q_from_flow(Z[0],B,ar,S)
        if np.max(abs(qn-opt['q'][0]))>1.e-4 or np.any(Tn>U[0]+1e-5) or np.any(Tn<L[0]-1e-5):continue
        if V82_A2_MODE=='close_direct' and np.sum(qn)>=np.sum(q0)-1.e-5:continue
        if guarded:
            # Positive multi-step proxy gain can hide a more expensive executed
            # first step. Coasting is not pre-cooling: require resource savings
            # at the measured initial state and lower total sensible service,
            # while retaining the complete native/uncertainty/recovery checks.
            if not _a2_coast_resource_guard(ar0,q0,s0,r0,p0,ar,qn,ss,rr,p,ret,out,fan,a.COOL_COP):
                C['a2_close_resource_veto']+=1;continue

        E=np.maximum(.02,sig)
        hot=(F+E+g*ar*min(ss,rr*(ret+.25)+(1-rr)*out))/(1+g*ar)
        hot0=(F+E+g*ar0*min(s0,r0*(ret+.25)+(1-r0)*out))/(1+g*ar0)
        cold=(F-E+g*ar*min(ss,rr*(ret-.25)+(1-rr)*out))/(1+g*ar)
        cold0=(F-E+g*ar0*min(s0,r0*(ret-.25)+(1-r0)*out))/(1+g*ar0)
        hotbound=np.where(confirmed,np.maximum(hot0,U[0]+E),np.maximum(hot0,hi)+.015) if adaptive else np.maximum(hot0,hi)+.015
        if np.any(hot>hotbound) or np.any(cold<np.minimum(cold0,lo)-1.e-7):continue
        if np.max(abs(ar-ar0))<1e-6 and abs(ss-s0)<1e-7 and abs(rr-r0)<1e-7 and abs(p-p0)<1e-7:continue
        selected=(ss,rr,p,dm,ar,vl,S,gain);break
    if selected is None:C['a2_close_gain_reject']+=1;return base
    ss,rr,p,dm,ar,vl,S,gain=selected
    d[u['run']]=1;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*p*p-1,-1,1);c[u['recirc']]=2*rr-1
    for z,dd in zip(u['zones'],dm):c[z['damper']]=2*dd-1
    C['a2_close_selected']+=1;C['a2_close_proxy_saving']+=float(gain)
    return ar,ar*S,vl

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if not _a2_close_enabled():return result
        try:return _a2_close(self,unit,outside,current,demand,lower,low,high,continuous,discrete,result,flush_only)
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):
            V82_COUNTER['a2_close_error']+=1;return result


def _a2_history_open_weights(history,slot,N,H,n):
    """Past observed-day posterior counts, aligned to first public arrival.
    No current-day future truth. Shrink room shares toward uniform until
    several completed matching days have supplied evidence.
    """
    profiles=[]
    for p,head,valid in history[-10:]:
        p,head,valid=np.asarray(p),np.asarray(head),np.asarray(valid)
        if p.ndim!=3 or p.shape[:2]!=(288,n) or head.shape!=(288,) or valid.shape!=(288,) or not valid.all():continue
        pos=np.flatnonzero(head>0)
        if not len(pos):continue
        first=int(pos[0])
        if first+H-N+1>=288:continue
        ix=np.clip(first+np.arange(H)-(N-1),0,287)
        q=p[ix]
        if not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(-1),1.,atol=2e-6):continue
        mu=q@np.arange(q.shape[-1],dtype=float)
        mu[head[ix]<=0]=0.
        profiles.append(mu)
    if len(profiles)<3:return None
    mu=np.mean(profiles,axis=0)
    # Pseudo-count floor for every room and finite nonzero normalization.
    share=(mu+.10)/(mu.sum(-1,keepdims=True)+.10*n)
    share=(len(profiles)*share+2./n)/(len(profiles)+2.)
    return share
