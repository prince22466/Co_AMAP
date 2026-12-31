"""V82 attempt_1: discrete AHU coast, recirculation, SAT and fan trim.

It runs after V81's dispatch but before the common water transaction. No
direct edits to final actions, no evaluator inputs. Use exact legal quantized
rows, native thermal model and identical receding-horizon continuation.
"""
V82_A1_COUNTER = collections.Counter()
V82_A1_MODE = "joint"
V82_A1_FORCE = None

def _a1_choose(a,u,out,x,demand,lower,low,high,c,d,base,flush):
    C=V82_A1_COUNTER
    sl=a.slices.get(id(u))
    C['dispatch']+=1
    for veto,key in [(sl is None,'mapping'),(flush,'flush'),(not a.ctx_now,'not_now'),
                     (a.ctx_eod_off or a.ctx_empty or a.holiday_mode,'closed'),
                     (not a.mpc_enabled,'mpc_disabled'),(getattr(a,'_v73_planner_blocked',True),'planner_blocked'),
                     (getattr(a,'_dayrx_failed',False),'dayrx_failed'),
                     (not getattr(a.baseline,'_v73_complete_mapping',False),'incomplete_map'),
                     (not d[u['run']],'already_off')]:
        if veto:C['veto_'+key]+=1;return None
    if getattr(a,'_v73_planning_intent',None) is None:
        C['no_occupancy_intent']+=1
        # These proposals require no vacant-room permission: use real comfort
        # for every room and retain all native physical/safety gates.
    r=a.response;lo,hi=map(float,a.baseline.comfort)
    g=r.gain[sl];m=r.memory[sl];sigma=r.sigma[sl];F=low-g*lower
    n=len(x);ar0,I0,v0=map(lambda z:np.asarray(z,float),base)
    if (not np.isfinite(out) or not np.isfinite(a.ctx_tank) or not 310<=a.ctx_tank<=350
        or any(np.shape(z)!=(n,) or not np.isfinite(z).all() for z in (x,F,g,m,sigma,ar0,I0,v0,low,high))
        or np.any(g<=0) or np.any(sigma<0) or np.any(ar0<=0) or np.any(v0<0) or np.any(v0>1)):
        C['invalid_input']+=1;return None
    vac=(low<lo-.5)&(high>hi+.5)
    if any(a._emergency_risk(x,F,~vac,lo,hi,True)):C['veto_emergency']+=1;return None
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .1
    rmax=min(.7,lim.max_recirc if lim else .7)
    amax=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:amax=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    cap=amax*a.AIR_RHO_CP
    a._cur_ahu_idx=a._ahu_index(u)
    area=a.areas[id(u)];ret=float(area@x)
    p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))));s0=295+10*float(c[u['supply']])
    r0=min(rmax,(1+float(c[u['recirc']]))*.5)
    dam0=np.array([(1+float(c[z['damper']]))*.5 for z in u['zones']])
    S0=min(s0,r0*ret+(1-r0)*out)
    tank=350. if a.instant_boiler is True else min(350.,a.ctx_tank)
    def heat(v,ar,S,Tw):return np.minimum(v*a.WATER*np.maximum(0.,Tw-S),ar*np.maximum(0.,a.DISCHARGE-S))
    h0=heat(v0,ar0,S0,350.)
    if (not np.allclose(ar0,a.AIR*p0*dam0,rtol=3e-6,atol=3e-6)
        or not np.allclose(I0,ar0*S0+h0,rtol=3e-6,atol=3e-6)):
        C['physics_veto']+=1;return None
    T0=(F+g*(ar0*S0+heat(v0,ar0,S0,tank)))/(1+g*ar0)
    T350=(F+g*I0)/(1+g*ar0)
    sm=np.clip(a.base_margin+a.sigma_mult*sigma,.015,.095)
    we,wg,occ,te,tg,ts=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon)
    if not np.isfinite(np.r_[we,wg,te,tg,ts]).all():return None
    C['eligible']+=1
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    pump=(.108*math.sqrt(20.)/3600.)*(2000./.98)
    def energy(s,rr,p,ar,v):
        mix=rr*ret+(1-rr)*out;S=min(s,mix)
        el=ar.sum()*(fan*p*p*(2-rr)+max(0,mix-S)/a.COOL_COP)+pump*v.sum()*v.max()**2
        gas=heat(v,ar,S,tank).sum()
        return float(we[0]*el+wg[0]*gas)
    E0=energy(s0,r0,p0,ar0,v0)
    ref=(True,s0,r0,p0,dam0,ar0,v0,'native')
    rows=[ref];proposals=[]
    if V82_A1_MODE in ('joint','coast','pulse','pulse_relaxed'):
        # No occupancy guess grants OFF. Every served room must have thermal
        # reserve for the next two calls including uncertainty.
        b=np.maximum(.035,1.5*np.minimum(.3,sigma))
        f2=F+m*(F-x)
        if (np.all(x>=lo+b) and np.all(x<=hi-b)
            and np.all(F>=lo+b) and np.all(F<=hi-b)
            and (V82_A1_MODE in ('pulse','pulse_relaxed') or (np.all(f2>=lo+2*b) and np.all(f2<=hi-2*b)))):
            z=np.zeros(n);rows.append((False,305.,rmax,pmin,np.full(n,dmin),z,z,'off'))
            C['off_proposed']+=1
        elif V82_A1_MODE=='pulse_relaxed' and np.all(v0<1.e-9) and np.all(demand<=1.e-8):
            # One-step defer when no room needs heat, forecast excursions
            # are small and a legal next-step cooling action can recover.
            # No unobserved occupancy labels. Real band applies to every room.
            f2=F+m*(F-x)
            Srec=min(285.,rmax*ret+(1-rmax)*out)
            armax=min(a.AIR*1.6,cap/n)
            Trec=(f2+g*armax*Srec)/(1+g*armax)
            if (np.all(x>=lo+.04) and np.all(x<=hi+.08)
                and np.all(F-b>=lo+.025) and np.all(F+b<=hi+.10)
                and np.all(Trec>=lo+.015) and np.all(Trec<=hi-.015)):
                z=np.zeros(n);rows.append((False,305.,rmax,pmin,np.full(n,dmin),z,z,'off_recover'))
                C['off_recover_proposed']+=1
    if V82_A1_MODE in ('joint','continuous'):
        # Both endpoints of outdoor-air range and the mixed-air breakpoints.
        # 100% outside air is optional, not automatic: cold air could add gas
        # reheat and exhaust-fan electricity.
        rs=[r0,rmax]
        if out<ret-.3 and np.any(T0<F-.005):
            rs += [0.,.5*rmax,float(np.clip((S0-out)/(ret-out),0.,rmax))]
        rs=sorted(set(round(float(v),7) for v in rs))
        ss=sorted(set([s0,285.,289.,293.,297.,301.,305.]))
        # Inverse service at the actual tank temperature. A second target
        # removes only small unnecessary service where the room stays inside
        # its adaptive guard; do not rely on vacant-room labels for OFF.
        target=np.clip(F,lo+sm,hi-sm)
        target=np.where(vac,T0,np.clip(target,T0-.12,T0+.12))
        if getattr(a,'_v73_planning_intent',None) is None:target=T0.copy()
        ts0=np.stack([T0,target])
        for rr in rs:
            rr=min(rmax,(1+float(np.float32(2*rr-1)))*.5)
            for s in ss:
                s=295+10*float(np.float32((s-295)/10))
                S=min(s,rr*ret+(1-rr)*out)
                for k,T in enumerate(ts0):
                    q=(T-F)/g
                    # At a desired endpoint, q=air*(S-T)+coil_heat.
                    # Minimum flow for cooling and max discharge feasibility.
                    if np.any((q<0)&(S>=T)):continue
                    ar=np.where(q<0,-q/np.maximum(T-S,1e-8),q/np.maximum(a.DISCHARGE-T,1e-8))
                    p=max(pmin,float(ar.max())/a.AIR)
                    if p>max(p0,1.6)+1e-7:continue
                    p32=np.float32(.2*p*p-1)
                    if math.sqrt(max(0,5*(1+float(p32))))<p:p32=np.nextafter(p32,np.float32(np.inf))
                    p=math.sqrt(max(0,5*(1+float(p32))))
                    if p<pmin-1e-7 or p>max(p0,1.6)+1e-7:continue
                    dm=np.clip(ar/(a.AIR*p),dmin,1.)
                    dm=(1+(2*dm-1).astype(np.float32).astype(float))*.5
                    # Round upward for minimum/opening constraints.
                    dm=np.maximum(dm,dmin)
                    ar=a.AIR*p*dm
                    req=q+ar*(T-S)
                    # Excess passive heating/cooling at min flow is rejected
                    # by actual endpoint rather than inventing negative coils.
                    vl=np.clip(req/max(1e-8,a.WATER*(tank-S)),0.,1.)
                    if ar.sum()>cap or vl.max()>v0.max()+1e-8 or vl.sum()>v0.sum()+1e-8:continue
                    Tn=(F+g*(ar*S+heat(vl,ar,S,tank)))/(1+g*ar)
                    Tn350=(F+g*(ar*S+heat(vl,ar,S,350.)))/(1+g*ar)
                    # Protect already-outside rooms and prevent additional
                    # first-step discomfort at either tank bound.
                    if (np.any(Tn<np.minimum(lo,T0)-.001) or np.any(Tn>np.maximum(hi,T0)+.001)
                        or np.any(Tn350<np.minimum(lo,T350)-.001) or np.any(Tn350>np.maximum(hi,T350)+.001)
                        or np.any(np.abs(Tn-T)>.035)):continue
                    en=energy(s,rr,p,ar,vl)
                    if not np.isfinite(en) or en>=E0-max(1e-8,.003*E0):continue
                    name=('economizer' if rr<r0-.001 else 'recirc' if rr>r0+.001 else
                          'pressure' if p<p0-.001 else 'sat' if s>s0+.001 else 'service')
                    # Filter all proposals with approximate recovery charge
                    # before using native multi-step score on a bounded menu.
                    debt=np.sum(np.where(F>T0,np.maximum(Tn-T0,0.)*we[0]/a.COOL_COP,
                          np.maximum(T0-Tn,0.)*wg[0])/g)
                    proposals.append((en+.35*debt,(True,s,rr,p,dm,ar,vl,name)))
        # Retain best distinct proposals, with representation per mode.
        proposals.sort(key=lambda t:t[0])
        seen_labels=set()
        for _,row in proposals:
            if row[-1] in seen_labels:continue
            seen_labels.add(row[-1]);rows.append(row)
        for _,row in proposals:
            if len(rows)>=7:break
            if any(row[1:4]==q[1:4] and np.allclose(row[5],q[5],atol=1e-6,rtol=0) for q in rows):continue
            rows.append(row)
        C['continuous_proposed']+=len(proposals)
    if V82_A1_MODE in ('pulse','pulse_relaxed') and np.all(v0<1e-9) and np.all(demand<=1.e-8):
        # Deliberately create a small thermal reserve when a pulse can make
        # the entire AHU coasting-feasible afterward. No city/room identities.
        # Solve passive future temperatures as affine functions of the
        # first endpoint, not a fixed extra temperature or duty-cycle ratio.
        if (np.all(x>=lo+.05) and np.all(x<=hi+.15) and np.all(F>=lo+.05) and np.all((m>=0)&(m<1))):
            # Use building-adaptive local response with a first-step trust
            # margin. Every room must remain within the real comfort band.
            C['pulse_eligible']+=1
            sigma0=np.maximum(.02,np.minimum(.18,sigma))
            # y = first predicted temperature. free^+ = F + m*(y-x)
            # Later passive state follows the native advance recurrence.
            a_prev=np.ones(n);b_prev=np.zeros(n);af=m.copy();bf=F-m*x
            U=np.full(n,hi)-sigma0;L=np.full(n,lo)+sigma0
            prows=[]
            for h in range(1,7):
                margin=np.maximum(.025,sigma0*np.sqrt(h+1))
                if np.any(af<1e-5):break
                U=np.minimum(U,(hi-margin-bf)/af);L=np.maximum(L,(lo+margin-bf)/af)
                if h in (1,2,3,4,6) and np.all(U>=L):
                    # Only cool toward reserve. Never add heat, and never
                    # choose an endpoint requiring impossible passive warming.
                    T=np.maximum(L,np.minimum(U,F))
                    if np.all(T<=F+1e-8) and np.any(T<T0-.025) and np.all(T>=lo+.02):
                        for rr in (rmax,0.) if out<ret-.3 else (rmax,):
                            for s in (285.,min(305.,max(285.,s0)),290.):
                                S=min(s,rr*ret+(1-rr)*out)
                                if np.any((F>T+.001)&(T<=S+.05)):continue
                                ar=np.maximum(0.,F-T)/np.maximum(1e-8,g*np.maximum(T-S,.05))
                                row=_v82_quant_row(a,ar,s,rr,low,lower,ret,out,lim,cap,'pulse_'+str(h))
                                if row is None:continue
                                ss,rr,p,dm,ar,vl,name=row
                                S=min(ss,rr*ret+(1-rr)*out)
                                Tn=(F+g*ar*S)/(1+g*ar)
                                if np.any(Tn<L-.002) or np.any(Tn>U+.002):continue
                                # Score native continuation, not a forced
                                # sequence. A legal pulse must pay for
                                # itself in the next native rollout.
                                pick=(True,ss,rr,p,dm,ar,vl,name)
                                if any(pick[1:4]==q[1:4] and np.allclose(pick[5],q[5],atol=1e-6,rtol=0) for q in rows):continue
                                prows.append((energy(ss,rr,p,ar,vl),pick))
                anew=af+m*(af-a_prev);bnew=bf+m*(bf-b_prev)
                a_prev,b_prev=af,bf;af,bf=anew,bnew
            # Preserve one least-cost pulse per predicted coast duration,
            # preserving mode diversity with at most six extra scored rows.
            for h in (1,2,3,4,6):
                opts=[v for v in prows if v[1][-1]=='pulse_'+str(h)]
                if opts:rows.append(min(opts,key=lambda v:v[0])[1])
            C['pulse_proposed']+=len(prows)
    if len(rows)<2:return None
    C['scored']+=len(rows)-1
    run,sat,rec,peak,dd,air,valve,labels=zip(*rows)
    score,res,cold,hot=a._v74_rollout_score(np.array(run,bool),np.array(sat),np.array(rec),np.array(peak),
        np.stack(air),np.stack(valve),out,area,x,F,g,m,lo,hi,low,high,sm,vac,we,wg,occ,te,tg,ts,sl,False)
    if not np.isfinite(score[0]):C['native_nonfinite']+=1;return None
    if V82_A1_FORCE is not None:
        # Diagnostic only, never production. Choose a physically legal,
        # comfort-guarded rejected proposal and return to V81 next callback.
        ix=[i for i in range(1,len(rows)) if labels[i].startswith(V82_A1_FORCE)
            and np.isfinite(score[i]) and np.all(cold[i]<=cold[0]+.025)
            and np.all(hot[i]<=hot[0]+(.10 if labels[i]=='off_recover' else .025))]
        if not ix:return None
        i=min(ix,key=lambda i:score[i]);C['forced_'+labels[i]]+=1
        C['forced_predicted_delta']+=float(score[i]-score[0])
        return rows[i]
    # Compare combined monetary/carbon energy proxy, not individual fuels.
    # Per-room comfort is independently guarded across the complete horizon.
    for i in np.argsort(score):
        if not i or not np.isfinite(score[i]) or score[i]>=score[0]-max(1e-8,.005*abs(score[0])):continue
        tol=.10 if labels[i]=='off_recover' else .025
        if (np.any(cold[i]>cold[0]+.025) or np.any(hot[i]>hot[0]+tol)
            or not np.isfinite(res[i]).all() or res[i].sum()>=res[0].sum()-1e-8):
            C['guard_reject']+=1;continue
        C['selected_'+labels[i]]+=1
        C['proxy_saving']+=float(score[0]-score[i])
        return rows[i]
    C['ranking_reject']+=1
    return None

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if V82_A1_MODE=='off':return result
        try:
            row=_a1_choose(self,unit,outside,current,demand,lower,low,high,continuous,discrete,result,flush_only)
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError) as e:
            V82_A1_COUNTER['error_'+type(e).__name__]+=1;return result
        if row is None:return result
        on,s,rr,p,dm,ar,vl,lab=row
        discrete[unit['run']]=int(on)
        continuous[unit['pressure']]=np.clip(.2*p*p-1.,-1.,1.) if on else -1.
        continuous[unit['supply']]=(s-295.)/10. if on else 1.
        continuous[unit['recirc']]=2*rr-1. if on else 1.
        for z,v in zip(unit['zones'],dm):continuous[z['damper']]=2*v-1. if on else -1.
        S=min(s,rr*float(self.areas[id(unit)]@current)+(1-rr)*outside)
        heat=np.minimum(vl*self.WATER*max(0.,350.-S),ar*np.maximum(0.,self.DISCHARGE-S))
        return ar,ar*S+heat,vl
