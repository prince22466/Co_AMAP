"""Partial-air allocation experiments: use actual dispatched baseline as comparator."""
import math
import numpy as np

def equivalent_air_proposal(air, val, peak, supply, cold_tank, full_tank,
                            idle, gain, probability, min_peak, min_damper,
                            AIR, WATER, DISCHARGE, fraction):
    """Lower feasible unit flow, preserving nominal first-step T exactly.
    Candidate pressure and dampers are quantized before reheat solve.
    The controller must additionally apply shared and uncertainty score gates.
    """
    ar,v,i,g,p=[np.asarray(z,float) for z in (air,val,idle,gain,probability)]
    if not (ar.ndim==1 and all(z.shape==ar.shape and np.isfinite(z).all() for z in (ar,v,i,g,p))
            and np.all(g>0.) and np.all((p>=0.)&(p<=1.)) and np.all((v>=0.)&(v<=1.))):
        return None
    if not all(map(math.isfinite,(peak,supply,cold_tank,full_tank,min_peak,min_damper,AIR,WATER,DISCHARGE,fraction))):
        return None
    if not (peak>=min_peak>0 and 0<=min_damper<=1 and AIR>0 and WATER>0 and 0<fraction<=1 and cold_tank<=full_tank and np.all(ar>=0)):
        return None
    cap=WATER*max(0.,cold_tank-supply)
    heat=np.minimum(v*cap,ar*max(0.,DISCHARGE-supply))
    temp=(i+g*(ar*supply+heat))/(1.+g*ar)
    q=(temp-i)/g
    # Lower flow bound for nonnegative reheat and discharge cap. If an
    # existing zone cannot reduce airflow while maintaining modeled
    # service, its original flow is left unchanged.
    floor=np.full_like(ar,AIR*peak*min_damper)
    floor=np.maximum(floor,np.divide(np.maximum(0.,-q),temp-supply,
                     out=np.zeros_like(ar),where=temp>supply+1.e-9))
    floor=np.maximum(floor,np.divide(np.maximum(0.,q),DISCHARGE-temp,
                     out=np.zeros_like(ar),where=DISCHARGE>temp+1.e-9))
    floor=np.where((temp>=DISCHARGE-1.e-9)&(q>0.),ar,floor)
    floor=np.minimum(ar,np.maximum(0.,floor))
    ar_goal=ar-fraction*p*np.maximum(0.,ar-floor)
    if not np.any(ar_goal<ar-1.e-8):return None
    target_peak=max(min_peak,float(np.max(ar_goal))/AIR)
    p32=np.float32(.2*target_peak**2-1.)
    if math.sqrt(max(0.,5.*(float(p32)+1.)))<target_peak:p32=np.nextafter(p32,np.float32(np.inf))
    pk=math.sqrt(max(0.,5.*(float(p32)+1.)))
    if not (min_peak-1e-8<=pk<=peak+1e-8):return None
    dm=ar_goal/(AIR*pk)
    if np.any(dm<min_damper-1.e-8) or np.any(dm>1+1.e-8):return None
    dm32=np.asarray(2.*np.clip(dm,min_damper,1.)-1.,dtype=np.float32)
    d=(dm32.astype(float)+1.)/2.
    a=AIR*pk*d
    if (np.any(a>ar+2.e-7) or not np.allclose(a[p==0.],ar[p==0.],rtol=2.e-7,atol=2.e-7)
            or np.any(d<min_damper-1.e-7) or not np.any(a<ar-1.e-8)):return None
    required=q+a*(temp-supply)
    if np.any(required< -1.e-7) or np.any(required>a*max(0.,DISCHARGE-supply)+1.e-7):return None
    if cap<=1.e-12:
        if np.any(required>1.e-7):return None
        new_v=np.zeros_like(v)
    else:new_v=np.clip(required,0.,None)/cap
    if np.any(new_v>1.) or new_v.sum()>v.sum()+1.e-12 or new_v.max()>v.max()+1.e-12:return None
    h=np.minimum(new_v*cap,a*max(0.,DISCHARGE-supply))
    actual=(i+g*(a*supply+h))/(1.+g*a)
    if not np.allclose(actual,temp,atol=1.e-8,rtol=0.):return None
    return pk,d,a,new_v

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        sl=self.slices.get(id(unit))
        if (sl is None or flush_only or not self.ctx_now or self.ctx_empty or self.ctx_eod_off
                or not discrete[unit['run']] or not self.mpc_enabled or getattr(self,'_v73_planner_blocked',True)):
            return result
        self._v73_note('allocation_calls')
        try:
            n=len(self.response.gain)
            pp=partial_probability(self,float(self.ctx_people),n)
            if pp is None:self._v73_note('allocation_unsupported');return result
            prob,valid=pp
            p=prob[sl].copy()
            if self._v73_planning_intent is not None:p*=1.-np.asarray(self._v73_planning_intent['urgency'],float)[sl]
            rlo,rhi=map(float,self.baseline.comfort)
            gain=self.response.gain[sl];sigma=self.response.sigma[sl];memory=self.response.memory[sl]
            idle=low-gain*lower
            vacant=(low<rlo-.5)&(high>rhi+.5)
            if any(self._emergency_risk(current,idle,~vacant,rlo,rhi,True)):return result
            # A room currently outside true comfort does not lose service.
            p=np.where(valid[sl]&(current>=rlo)&(current<=rhi)&(self.response.last[sl]>=rlo)&(self.response.last[sl]<=rhi),p,0.)
            if not np.any(p>0.):return result
            area=self.areas[id(unit)]
            returning=float(np.dot(area,current))
            sat=295.+10.*float(continuous[unit['supply']]);rc=(float(continuous[unit['recirc']])+1.)/2.
            pk=math.sqrt(max(0.,5.*(1.+float(continuous[unit['pressure']]))))
            dm=np.array([(float(continuous[z['damper']])+1.)/2. for z in unit['zones']])
            native_Ar=np.asarray(result[0],float);native_v=np.asarray(result[2],float)
            if not np.allclose(native_Ar,self.AIR*pk*dm,rtol=2.e-6,atol=2.e-6):self._v73_note('allocation_inconsistent');return result
            supply=min(sat,rc*returning+(1.-rc)*outside)
            tank=350. if self.instant_boiler is True else self.ctx_tank
            limits=self._running_limits()
            minp=limits.min_peak if limits is not None else 1.
            mind=limits.min_damper if limits is not None else .10
            if not (310.<=tank<=350. and 285.<=sat<=305. and 0.<=rc<=.7000001 and np.isfinite(sigma).all() and np.all(sigma>=0.) and np.isfinite(memory).all() and np.all((memory>=0)&(memory<=1))):return result
            bank=[(pk,dm,native_Ar,native_v)]
            for f in (.5,1.):
                alt=equivalent_air_proposal(native_Ar,native_v,pk,supply,tank,350.,idle,gain,p,minp,mind,self.AIR,self.WATER,self.DISCHARGE,f)
                if alt is not None and not any(np.allclose(alt[2],s[2],atol=1e-10,rtol=0.) for s in bank):
                    bank.append(alt)
            if len(bank)==1:self._v73_note('allocation_no_feasible_equiv');return result
            self._v73_note('allocation_proposals',len(bank)-1)
            w_e,w_g,occ,te,tg,ts=self._step_weights(self.horizon,self.ctx_now,self.ctx_soon)
            safe_margin=np.clip(self.base_margin+self.sigma_mult*sigma,.015,.095)
            scores,resources,cold,hot=self._v74_rollout_score(np.ones(len(bank),bool),np.full(len(bank),sat),np.full(len(bank),rc),
                np.array([a[0] for a in bank]),np.stack([a[2] for a in bank]),np.stack([a[3] for a in bank]),
                outside,area,current,idle,gain,memory,rlo,rhi,low,high,safe_margin,vacant,
                w_e,w_g,occ,te,tg,ts,sl,False)
            if not (np.isfinite(scores[0]) and np.isfinite(resources[0]).all() and np.isfinite(cold[0]).all() and np.isfinite(hot[0]).all()):return result
            g=np.isfinite(scores)&np.isfinite(resources).all(axis=1)
            g&=np.all(resources<=resources[0]+1e-12,axis=1)
            g&=np.all(cold<=cold[0]+1e-10,axis=(1,2,3))
            g&=np.all(hot<=hot[0]+1e-10,axis=(1,2,3))
            g&=scores<scores[0]*(1.-self.min_gain_frac)-1e-8
            g[0]=False
            if not np.any(g):self._v73_note('allocation_no_supported_gain');return result
            k=int(np.argmin(np.where(g,scores,np.inf)))
            pressure,damper,air,valve=bank[k]
            # Exact air-side command reconstruction, then native final shared
            # HWS and legal action processing. Predicted equivalence is NOT
            # equivalence under real exogenous uncertainty.
            continuous[unit['pressure']]=np.clip(.2*pressure**2-1.,-1.,1.)
            for z,d in zip(unit['zones'],damper):continuous[z['damper']]=np.clip(2.*d-1.,-1.,1.)
            heat=np.minimum(valve*self.WATER*max(0.,350.-supply),air*max(0.,self.DISCHARGE-supply))
            self._v73_note('allocation_selected')
            self._v73_note('allocation_changed_rooms',np.count_nonzero(np.abs(air-native_Ar)>1.e-8))
            return air,air*supply+heat,valve
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):
            self._v73_note('allocation_invalid')
            return result

class TransferPolicy(TransferPolicy):
    pass
