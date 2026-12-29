"""Experimental minimum thermal service candidates with native scoring unchanged."""
import math
import numpy as np

def minservice_rows(actor, outside, returning, current, idle, gain, low, high,
                    real_low, real_high, demand, lower, vacant, safe_margin,
                    run0,sat0,recirc0,peak0,dampers,air0,valve0,limits):
    """Minimize first-step dry cooling at both native return/drift corners.

    Keep native candidate families, native rollout and all first-step guards.
    Target both legal and the controller's existing uncertainty margin, and
    reuse the available SAT/recirculation menu rather than tune to one climate.
    Every candidate is projected, re-decoded and evaluated for actual command
    geometry before being supplied to the unchanged scorer.
    """
    if not getattr(actor,'ctx_now',False) or getattr(actor,'ctx_empty',False) or getattr(actor,'ctx_eod_off',False):
        return [],'context'
    if getattr(actor,'holiday_mode',False) or not np.any(~vacant):
        return [],'context'
    arrays=(current,idle,gain,low,high,demand,lower,safe_margin)
    if not all(np.shape(x)==np.shape(current) and np.isfinite(x).all() for x in arrays) or np.any(gain<=0) or not math.isfinite(outside) or not math.isfinite(returning):
        return [],'invalid'
    if np.any(demand>1e-10) or not np.any(demand<0) or not bool(run0[0]) or np.any(valve0[0]>1e-10):
        return [],'not_dry'
    # Existing legal equipment limits; retain native normal-dispatch peak bound.
    pmin=limits.min_peak if limits is not None else 1.0
    dmin=limits.min_damper if limits is not None else .10
    rmax=min(.70,limits.max_recirc if limits is not None else .70)
    ac=actor.AIR
    maxvol=actor.MAX_FLOW_M3_S
    if actor.adaptive_hvac and actor.hvac_id is not None and actor._cur_ahu_idx is not None:
        maxvol=actor.hvac_id.get_ahu_max_flow(actor._cur_ahu_idx,emergency=False)
    cap=maxvol*actor.AIR_RHO_CP
    if not (0<pmin<=1.60 and 0<=dmin<=1 and 0<=rmax<=1 and ac>0 and cap>0):return [],'limits'
    pairs=sorted({(float(s),float(r)) for on,s,r in zip(run0,sat0,recirc0) if on})
    rows=[];fails={}
    def fail(reason):fails[reason]=fails.get(reason,0)+1
    for use_margin in (False,True):
        L=np.where(vacant,low,real_low+(safe_margin if use_margin else 0.))
        U=np.where(vacant,high,real_high-(safe_margin if use_margin else 0.))
        if np.any(L>=U):continue
        for sat,r in pairs:
            # Legal float32 command reconstruction, not just continuous optimizer values.
            sat=295.+10.*float(np.float32((sat-295.)/10.))
            r=min(rmax,(1.+float(np.float32(2.*min(r,rmax)-1.)))*.5)
            Sc=min(sat,r*(returning-.25)+(1.-r)*outside)
            Sh=min(sat,r*(returning+.25)+(1.-r)*outside)
            S=min(sat,r*returning+(1.-r)*outside)
            # Strict dry cooling only. If a candidate supply cannot cool any room
            # needing reduction, or would require heat, abstain.
            gap=U-Sh
            if np.any((idle+.02>U)&(gap<=0.)) or np.any(idle-.02<L):
                fail('temperature_infeasible');continue
            required=np.maximum(0.,idle+.02-U)/(gain*np.maximum(gap,1e-12))
            p_req=max(pmin,float(np.max(required))/ac)
            if not math.isfinite(p_req) or p_req>1.60:fail('peak');continue
            p32=np.float32(.2*p_req*p_req-1.)
            p=math.sqrt(max(0.,5.*(float(p32)+1.)))
            if p<p_req:
                p32=np.nextafter(p32,np.float32(np.inf));p=math.sqrt(max(0.,5.*(float(p32)+1.)))
            if p>1.60+1e-7:fail('peak');continue
            reqd=np.maximum(dmin,required/(ac*p))
            if np.any(reqd>1.+1e-10):fail('damper');continue
            d32=(2.*np.minimum(1.,reqd)-1.).astype(np.float32)
            d=(d32.astype(float)+1.)*.5
            below=d<reqd
            d32[below]=np.nextafter(d32[below],np.float32(np.inf))
            d=(d32.astype(float)+1.)*.5
            air=ac*p*d
            # Only physically admissible rows, no cap/command clipping.
            if np.any(d<dmin-1e-10) or np.any(d>1.) or air.sum()>cap:
                fail('capacity');continue
            # Match both native perturbations. Permit numerical roundoff only.
            tc=(idle-.02+gain*air*Sc)/(1+gain*air)
            th=(idle+.02+gain*air*Sh)/(1+gain*air)
            if np.any(tc<L-2e-6) or np.any(th>U+2e-6):
                fail('floor_or_corner');continue
            # Native projection would compute reheat against original lower/low.
            # Exclude rows that require any new water service.
            if np.any(lower-air*(S-low)>1e-8):
                fail('would_reheat');continue
            if any(on and abs(sat-s0)<1e-6 and abs(r-r0)<1e-6 and abs(p-p0)<1e-6 and np.allclose(air,a0,rtol=0,atol=2e-7) and np.all(v0==0) for on,s0,r0,p0,a0,v0 in zip(run0,sat0,recirc0,peak0,air0,valve0)):
                fail('duplicate_native');continue
            nominal_power=(air.sum()*(200./(1000.*actor.FAN_EFF*actor.AIR_RHO_CP))*(p*p)*(2.-r) + air.sum()*max(0.,r*returning+(1.-r)*outside-S)/actor.COOL_COP)
            rows.append((nominal_power,sat,r,p,d,air,np.zeros_like(air),'v80_minservice_margin' if use_margin else 'v80_minservice_legal'))
    # Select one best minimum service per target, not a Cartesian product.
    picks=[]
    for label in ('v80_minservice_margin','v80_minservice_legal'):
        options=sorted((q for q in rows if q[-1]==label),key=lambda q:q[0])
        if not options:continue
        row=options[0][1:]
        if any(abs(row[0]-old[0])<1e-7 and abs(row[1]-old[1])<1e-7 and abs(row[2]-old[2])<1e-7 and np.allclose(row[4],old[4],rtol=0,atol=2e-7) for old in picks):
            continue
        picks.append(row)
    return picks,fails
