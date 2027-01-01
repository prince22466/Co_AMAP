"""Public prequential thermal residual, excitation-gated RLS and covariance.
No simulator, reward, occupancy labels, building ID or future readings.
"""
import numpy as np
MODE='collect'
def set_mode(mode):global MODE;MODE=mode
def mode_has(name):
    return name in MODE.split('+')
def finite(x):return np.isfinite(x).all()
def relative(x):
    ok=np.isfinite(x)
    return x-np.median(x[ok]) if ok.any() else np.full_like(x,np.nan)
class AlignedRLS:
    """A per-zone model of sensor differences, with an implicit HVAC heat term.
    The input observed pair is the command from t-2, not t-1.  Parameter
    updates use only mature observations; innovation/uncertainty are evaluated
    with pre-update parameters and covariance.  Event labels are not used.
    """
    def __init__(self,gain,mem,ua,slab):
        n=len(gain);self.n=n
        self.theta=np.c_[np.clip(mem,.2,.9),np.clip(gain,.07,1.3),np.clip(2.5*ua,0,.2),np.clip(2*slab,0,.4),np.zeros(n)]
        self.initialP=np.diag([.18**2,.22**2,.018**2,.035**2,.035**2])
        self.P=np.broadcast_to(self.initialP,(n,5,5)).copy()
        self.noise=np.full(n,.025**2);self.count=np.zeros(n);self.exc=np.zeros(n)
        self.neval=np.zeros(n);self.err=np.zeros(n);self.native=np.zeros(n);self.cov_hits=np.zeros(n);self.scale=np.ones(n)
        self.native_all=0.;self.model_all=0.;self.all_n=0
        self.lag1_sum=0.;self.lag2_sum=0.;self.lag_n=0
        self.tick=None;self.heads=[];self.lastz=None;self.olderz=None
        self.last_q1=None;self.feat=np.full((n,12),np.nan,np.float32)
        self.sigma=np.full(n,.10);self.param_sigma=np.full(n,.10);self.trust=np.zeros(n,bool)
        self.applied=0;self.eligible=0
    @staticmethod
    def regressor(dprev,dq,outgap,slabgap):
        return np.c_[dprev,dq,outgap/10.,slabgap/4.,np.ones(len(dprev))]
    @staticmethod
    def predict_delta(theta,dprev,q,intercept,air,T,outgap,slabgap):
        x=AlignedRLS.regressor(dprev,intercept-air*T-q,outgap,slabgap)
        den=1.+theta[:,1]*air
        return np.sum(x*theta,axis=1)/den,x,den
    def _sequence(self,tick,head):
        continuous=(tick is not None and self.tick is not None and (tick-self.tick)%2016==1)
        if not continuous:
            self.heads=[];self.lastz=self.olderz=self.last_q1=None
        old=self.heads[-2:] if len(self.heads)>=2 else []
        self.heads=(self.heads+[head])[-3:];self.tick=tick
        stable=len(old)==2 and np.isfinite([*old,head]).all() and old[0]==old[1]==head
        return continuous,stable
    def observe(self,T,last,prev_delta,last_power,oi,oa,pi,pa,out,slab,head,tick,skip,native_forecast):
        n=self.n;T,last,prev_delta,last_power,oi,oa,pi,pa,out,slab=(np.asarray(x,float) for x in (T,last,prev_delta,last_power,oi,oa,pi,pa,out,slab))
        continuous,stable=self._sequence(tick,head)
        if not continuous or not all(x.shape==(n,) for x in (T,last,prev_delta,last_power,oi,oa,pi,pa,out,slab)):
            self.feat[:]=np.nan;self.trust[:]=False;return
        valid=np.isfinite(np.c_[T,last,prev_delta,last_power,oi,oa,pi,pa,out,slab]).all(1)&(oa>=0)&(pa>=0)
        valid &= not bool(skip)
        od=out-last;sd=slab-last;delta=T-last
        pred,xp,den=self.predict_delta(self.theta,prev_delta,last_power,oi,oa,last,od,sd)
        resid=delta-pred
        variance=np.maximum(.006**2,self.noise+np.einsum('ni,nij,nj->n',xp,self.P,xp)/den**2)
        std=np.sqrt(variance);std=np.clip(std,.006,.50)
        param=np.sqrt(np.maximum(0.,np.einsum('ni,nij,nj->n',xp,self.P,xp)))/den
        z=np.where(valid,np.clip(resid/std,-12,12),np.nan)
        zprev=np.full(n,np.nan) if self.lastz is None else self.lastz
        zolder=np.full(n,np.nan) if self.olderz is None else self.olderz
        dq=oi-oa*T-last_power
        # These dimensionless features are pre-update; even a large new
        # innovation cannot shrink its own denominator.
        self.feat=np.stack([z,relative(z),z-zprev,relative(z-zprev),z-.5*(zprev+zolder),relative(z-.5*(zprev+zolder)),delta/std,dq*self.theta[:,1]/std,pred/std,np.log(np.maximum(std,.006)/.025),param/std,np.log1p(self.count)],1).astype(np.float32)
        self.feat[~valid]=np.nan
        self.olderz=None if self.lastz is None else self.lastz.copy();self.lastz=z.copy()
        q1=pi-pa*T
        # Diagnostic comparison of the documented matured command and an
        # incorrectly one-step-advanced command on sufficiently excited ticks.
        if self.last_q1 is not None:
            bad,_,_=self.predict_delta(self.theta,prev_delta,self.last_q1,pi,pa,last,od,sd)
            match=valid&(np.abs(dq)>.08)&(np.abs(oi-pi)+(np.abs(oa-pa)*last)>.03)
            self.lag2_sum+=float(np.abs(resid[match]).sum());self.lag1_sum+=float(np.abs(delta[match]-bad[match]).sum());self.lag_n+=int(match.sum())
        self.last_q1=q1.copy()
        native_err=np.abs(np.asarray(native_forecast,float)-T) if native_forecast is not None else np.full(n,np.nan)
        good=valid&np.isfinite(native_err)&np.isfinite(resid)
        self.native_all+=float(native_err[good].sum());self.model_all+=float(np.abs(resid[good]).sum());self.all_n+=int(good.sum())
        active=good&(np.abs(dq)>.06)
        eta=1./np.minimum(self.neval+1.,144.)
        self.err[active]+=eta[active]*(np.abs(resid[active])-self.err[active]);self.native[active]+=eta[active]*(native_err[active]-self.native[active])
        self.cov_hits[active]+=eta[active]*((np.abs(resid[active])<=1.645*std[active])-self.cov_hits[active])
        self.neval+=active
        # Parameter identification gate: stable public aggregate and a true
        # input change or significant ongoing thermal excitation. No quiet
        # night update and no occupancy-event update. Independent noise
        # calibration is allowed on stable samples.
        gate=valid&stable&((np.abs(dq)>.08)|((np.abs(prev_delta)>.045)&((np.abs(oi-oa*T)>.10)|(np.abs(od)>3.))))
        gate &= np.isfinite(resid)&(np.abs(resid)<.35)
        self.eligible+=int(gate.sum())
        if gate.any():
            i=np.flatnonzero(gate);X=self.regressor(prev_delta,dq,od,sd)[i]
            P=self.P[i]/.9985
            v=np.einsum('nij,nj->ni',P,X)
            # Huber robust weight; inflate measurement variance for outliers.
            err=delta[i]-np.einsum('ni,ni->n',X,self.theta[i])
            weight=np.minimum(1.,np.maximum(.025,2.5*std[i])/np.maximum(np.abs(err),1e-8))
            R=np.maximum(self.noise[i],.006**2)/np.maximum(weight,.05)
            den2=np.einsum('ni,ni->n',X,v)+R
            K=v/den2[:,None]
            nexttheta=self.theta[i]+K*err[:,None]
            nexttheta=np.clip(nexttheta,[.15,.07,0.,0.,-.12],[.92,1.3,.25,.5,.12])
            nextP=P-v[:,:,None]*v[:,None,:]/den2[:,None,None]
            nextP=.5*(nextP+nextP.transpose(0,2,1))
            diag=np.diagonal(nextP,axis1=1,axis2=2)
            ok=np.isfinite(nextP).all((1,2))&np.isfinite(nexttheta).all(1)&(diag>=-1e-9).all(1)
            self.theta[i[ok]]=nexttheta[ok];self.P[i[ok]]=nextP[ok]
            self.count[i[ok]]+=1.;self.exc[i[ok]]+=np.minimum(4.,dq[i[ok]]**2)
        calm=valid&stable&np.isfinite(resid)
        # Process noise includes residual dynamics, robust to one-off spikes.
        err2=np.minimum(np.maximum(resid**2,.006**2),.15**2)
        self.noise[calm]=np.clip(.985*self.noise[calm]+.015*err2[calm],.006**2,.15**2)
        # Coverage controls scale; no blind day-count confidence.
        coverage=np.maximum(.5,self.cov_hits)
        self.scale=np.clip(np.sqrt(.90/coverage),1.,1.4)
        self.sigma=np.clip(std*self.scale,.008,.25);self.param_sigma=np.clip(param,.0,.25)
        self.trust=valid&(self.count>=24)&(self.exc>=.5)&(self.neval>=24)&(self.err<.98*self.native)&(self.cov_hits>=.75)
    def forecast(self,T,delta,observed_q,pi,pa,out,slab):
        theta=self.theta;dx,_,_=self.predict_delta(theta,delta,observed_q,pi,pa,T,out-T,slab-T)
        cur=T+dx;pending_q=pi-pa*cur
        slab_next=slab+.022*(cur-slab)
        d2,_,_=self.predict_delta(theta,dx,pending_q,np.zeros(self.n),np.zeros(self.n),cur,out-cur,slab_next-cur)
        return cur,cur+d2
    def risk(self,sl,H,native,margin,style='calibrated'):
        trust=self.trust[sl];n=len(trust)
        if not np.any(trust):return np.asarray(native,float),np.asarray(margin,float)
        # Use posterior covariance plus calibrated process noise. For a
        # candidate not observed before, retain nonzero uncertainty and the
        # baseline emergency fence. More conservative when variance is high.
        q=np.sqrt(self.noise[sl]+self.param_sigma[sl]**2)*self.scale[sl]
        q=np.clip(q,.008,.18)
        if style=='conservative':q=np.maximum(q,np.asarray(native,float))
        if style=='faster':q*=.8
        effective=np.where(trust,q,native)
        newmargin=np.where(trust,np.clip(1.645*effective,.018,.25),margin)
        if style=='conservative':newmargin=np.maximum(newmargin,margin)
        return effective,newmargin
def pulse_normalize(Z,X,rn,feat):
    """Same transform at training and inference. Remove raw thermal units
    from the split inputs; retain controls, flags, and contextual metadata."""
    R=len(Z);z=np.array(Z,dtype=float,copy=True);xx=dict(zip(rn,np.asarray(X,float).T))
    g=np.maximum(.07,xx['gain_K_per_kW']);std=np.maximum(.008,xx['prediction_sigma_K'])
    if feat is not None:
        # actual standardized residual comes from matured pre-update RLS.
        # Native sigma is used only to scale legacy thermal features.
        sd=np.clip(.025*np.exp(np.asarray(feat)[:,9]),.008,.25);std=np.where(np.isfinite(sd),sd,std)
    for k in (0,1,2,3,4,5,6,7,8,9,10,13):z[:,k]*=g/std
    for k in (11,12):z[:,k]/=std
    z[:,14]=np.log(np.maximum(.07,z[:,14])/.4);z[:,16]=np.log(np.maximum(.008,z[:,16])/.025)
    z[:,19]/=4.;z[:,20]/=10.;z[:,22]=relative(z[:,22])
    z=np.clip(z,-100.,100.)
    return np.c_[z,np.full((R,12),np.nan) if feat is None else feat].astype(np.float32)
def heat_normalize(Z,names,X,rn,feat):
    R=len(Z);z=np.array(Z,dtype=float,copy=True);xx=dict(zip(rn,np.asarray(X,float).T));g=np.maximum(.07,xx['gain_K_per_kW']);std=np.maximum(.008,xx['prediction_sigma_K'])
    if feat is not None:
        sd=np.clip(.025*np.exp(np.asarray(feat)[:,9]),.008,.25);std=np.where(np.isfinite(sd),sd,std)
    # Normalize power/heat-like values; keep log-excitation, count, rank,
    # clock and dimensionless occupancy priors. Temperature deviations use
    # their physical scale rather than raw absolute K.
    for j,k in enumerate(names):
        if k.startswith('heat_'):
            if k in ('heat_gain','heat_fit_error','heat_excitation','heat_background_count','heat_rank_relative'):continue
            z[:,j]*=g/std
        elif k in ('innovation','innovation_relative','innovation_per_area','observed_net','pending_net') or k.startswith('innovation_'):z[:,j]*=g/std
        elif k in ('room_delta','delta_relative','idle_minus_current') or k.startswith('delta_'):z[:,j]/=std
        elif k in ('measured_minus_high','measured_minus_low','current_minus_high','slab_gap','temp_relative'):z[:,j]/=3.
        elif k in ('outside_minus_room','outside_minus_high') or k.startswith('outdoor_'):z[:,j]/=10.
        elif k=='gain':z[:,j]=np.log(np.maximum(.07,z[:,j])/.4)
        elif k=='sigma':z[:,j]=np.log(np.maximum(.008,z[:,j])/.025)
        elif k=='log_area':z[:,j]=relative(z[:,j])
    return np.c_[np.clip(z,-100.,100.),np.full((R,12),np.nan) if feat is None else feat].astype(np.float32)

class NativeResidualRLS:
    """Identify a bounded correction around the already strong native
    passive+HVAC forecast, rather than refitting it from scratch.
    Uses exactly the matured t-2 command; no aggregate-change fit.
    """
    def __init__(self,n):
        self.n=n;self.beta=np.zeros((n,5))
        self.baseP=np.diag([.035**2,.035**2,.025**2,.025**2,.015**2])
        self.P=np.broadcast_to(self.baseP,(n,5,5)).copy();self.noise=np.full(n,.025**2);self.native_noise=np.full(n,.025**2);self.native_coverage=np.zeros(n);self.active_native_noise=np.full(n,.025**2);self.active_native_coverage=np.zeros(n)
        self.count=np.zeros(n);self.exc=np.zeros(n);self.neval=np.zeros(n);self.err=np.zeros(n);self.native=np.zeros(n);self.cov_hits=np.zeros(n);self.trust=np.zeros(n,bool)
        self.tick=None;self.heads=[];self.param_sigma=np.full(n,.04);self.sigma=np.full(n,.05);self.cal=np.ones(n)
        self.all_n=0;self.native_all=0.;self.model_all=0.;self.applied=0
    @staticmethod
    def phi(d,q,og,sg):
        return np.c_[np.clip(d/.10,-4.,4.),np.clip(q,-4.,4.),np.clip(og/10.,-4.,4.),np.clip(sg/4.,-4.,4.),np.ones(len(d))]
    def observe(self,T,last,prev_delta,last_power,oi,oa,out,slab,head,tick,skip,native_forecast):
        continuous=tick is not None and self.tick is not None and (tick-self.tick)%2016==1
        if not continuous:self.heads=[]
        stable=len(self.heads)>=2 and np.isfinite([*self.heads[-2:],head]).all() and self.heads[-2]==self.heads[-1]==head
        self.heads=(self.heads+[head])[-3:];self.tick=tick
        if not continuous or skip or native_forecast is None:
            self.trust[:]=False;return
        T,last,prev_delta,last_power,oi,oa,out,slab,native_forecast=(np.asarray(x,float)for x in (T,last,prev_delta,last_power,oi,oa,out,slab,native_forecast))
        dq=oi-oa*T-last_power;X=self.phi(prev_delta,dq,out-last,slab-last)
        e=T-native_forecast
        valid=np.isfinite(np.c_[X,e,T,oi,oa]).all(1)&(oa>=0)
        pred=np.clip(np.sum(X*self.beta,axis=1),-.12,.12);r=e-pred
        v=np.maximum(0.,np.einsum('ni,nij,nj->n',X,self.P,X));sig=np.sqrt(self.noise+v)
        self.native_all+=float(np.abs(e[valid]).sum());self.model_all+=float(np.abs(r[valid]).sum());self.all_n+=int(valid.sum())
        active=valid&(np.abs(dq)>.05)
        eta=1./np.minimum(self.neval+1.,144.)
        self.err[active]+=eta[active]*(np.abs(r[active])-self.err[active]);self.native[active]+=eta[active]*(np.abs(e[active])-self.native[active])
        self.cov_hits[active]+=eta[active]*((np.abs(r[active])<=1.645*sig[active])-self.cov_hits[active])
        native_sd=np.sqrt(self.native_noise+v)
        self.native_coverage[active]+=eta[active]*((np.abs(e[active])<=1.645*native_sd[active])-self.native_coverage[active])
        active_sd=np.sqrt(self.active_native_noise+v)
        self.active_native_coverage[active]+=eta[active]*((np.abs(e[active])<=1.645*active_sd[active])-self.active_native_coverage[active])
        self.active_native_noise[active]=np.clip(.97*self.active_native_noise[active]+.03*np.clip(e[active]**2,.006**2,.20**2),.006**2,.20**2)

        self.neval+=active
        gate=valid&stable&((np.abs(dq)>.08)|((np.abs(prev_delta)>.045)&(np.abs(oi-oa*T)>.10)))&(np.abs(r)<.25)
        if gate.any():
            i=np.flatnonzero(gate);P=self.P[i]/.999;phi=X[i];v0=np.einsum('nij,nj->ni',P,phi)
            w=np.minimum(1.,np.maximum(.015,2.5*sig[i])/np.maximum(np.abs(r[i]),1e-8))
            den=np.einsum('ni,ni->n',phi,v0)+np.maximum(self.noise[i],.006**2)/np.maximum(w,.05)
            b=np.clip(self.beta[i]+v0*r[i,None]/den[:,None],-.065,.065)
            pn=P-v0[:,:,None]*v0[:,None,:]/den[:,None,None];pn=.5*(pn+pn.transpose(0,2,1))
            ok=np.isfinite(b).all(1)&np.isfinite(pn).all((1,2))&(np.diagonal(pn,axis1=1,axis2=2)>=-1e-9).all(1)
            self.beta[i[ok]]=b[ok];self.P[i[ok]]=pn[ok];self.count[i[ok]]+=1.;self.exc[i[ok]]+=np.minimum(4,dq[i[ok]]**2)
        calm=valid&stable
        self.noise[calm]=np.clip(.985*self.noise[calm]+.015*np.clip(r[calm]**2,.006**2,.15**2),.006**2,.15**2)
        self.native_noise[calm]=np.clip(.985*self.native_noise[calm]+.015*np.clip(e[calm]**2,.006**2,.15**2),.006**2,.15**2)
        self.cal=np.clip(np.sqrt(.9/np.maximum(.5,self.cov_hits)),1.,1.4)
        self.param_sigma=np.sqrt(v);self.sigma=np.clip(sig*self.cal,.008,.25)
        self.trust=valid&(self.count>=24)&(self.exc>=.5)&(self.neval>=24)&(self.err<.985*self.native)&(self.cov_hits>=.75)
    def corrections(self,T,delta,Q,pi,pa,cur,idle,out,slab):
        pending=pi-pa*cur
        x1=self.phi(delta,pending-Q,out-T,slab-T)
        dc=np.clip(np.sum(x1*self.beta,1),-.08,.08)
        x2=self.phi(cur-T,-pending,out-cur,slab-cur)
        di=np.clip(dc+np.sum(x2*self.beta,1),-.12,.12)
        return dc,di
    def risk(self,sl,H,native,margin,style='calibrated'):
        if style=='adaptive_cov':
            # Active-service error regime, not the much quieter overnight
            # process noise. Cold-start posterior is deliberately conservative.
            cov=self.active_native_coverage[sl]
            support=np.minimum.reduce([np.clip(self.count[sl]/40.,0.,1.),
                 np.clip(self.exc[sl]/.75,0.,1.),np.clip(self.neval[sl]/32.,0.,1.)])
            cal=np.clip(np.sqrt(.90/np.maximum(.35,cov)),1.,1.65)
            q=np.clip(np.sqrt(self.active_native_noise[sl]+self.param_sigma[sl]**2)*cal,.008,.18)
            target=np.clip(1.645*q,.018,.25)
            # Do not reward a low-coverage estimator by shrinking the bound.
            target=np.where(cov>=.70,target,np.maximum(target,margin))
            conservative=np.maximum(margin,target)
            return np.maximum(.008,(1-support)*np.maximum(native,q)+support*q), (1-support)*conservative+support*target
        if style=='variance_only':
            tr=(self.count[sl]>=24)&(self.exc[sl]>=.5)&(self.neval[sl]>=24)&(self.native_coverage[sl]>=.85)
            if not np.any(tr):return np.asarray(native,float),np.asarray(margin,float)
            # If mean prediction stays native, uncertainty must include the
            # native residual, not the smaller corrected residual.
            scale=np.clip(np.sqrt(.90/np.maximum(.5,self.native_coverage[sl])),1.,1.4)
            q=np.clip(np.sqrt(self.native_noise[sl]+self.param_sigma[sl]**2)*scale,.008,.18)
            eff=np.where(tr,q,native)
            return eff,np.where(tr,np.clip(1.645*eff,.018,.25),margin)
        tr=self.trust[sl]
        if not np.any(tr):return np.asarray(native,float),np.asarray(margin,float)
        q=np.clip(np.sqrt(self.noise[sl]+self.param_sigma[sl]**2)*self.cal[sl],.008,.18)
        effective=np.where(tr,q,native)
        newmargin=np.where(tr,np.clip(1.645*effective,.018,.25),margin)
        return effective,newmargin

def native_standardized(T,forecast,sigma,zprev=None,zolder=None):
    """Native one-step forecast error with lag-aligned, pre-update sigma."""
    a,b,s=(np.asarray(x,np.float32).astype(float) for x in (T,forecast,sigma))
    z=np.clip((a-b)/np.maximum(.008,s),-12.,12.)
    p=np.full_like(z,np.nan) if zprev is None else zprev
    o=np.full_like(z,np.nan) if zolder is None else zolder
    return np.stack([z,relative(z),z-p,relative(z-p),z-.5*(p+o),relative(z-.5*(p+o))],1).astype(np.float32)

def model_blend_weight(est,n,adaptive=False):
    """No hidden loss or occupancy. New model receives increasing weight
    only as the online per-room estimator accumulates measured excitation.
    A positive base blend preserves useful cold-start normalized priors."""
    if not adaptive:return np.full(n,.5)
    if est is None:return np.zeros(n)
    count=np.asarray(est.count,float);exc=np.asarray(est.exc,float)
    if count.shape!=(n,) or not np.isfinite(count).all() or not np.isfinite(exc).all():return np.zeros(n)
    support=np.minimum(np.clip(count/40.,0.,1.),np.clip(exc/1.5,0.,1.))
    return .20+.55*support

def model_core_phase(head,day_peak,building_peak,hour,morning,now):
    if not now or not np.isfinite([head,day_peak,building_peak,hour,morning]).all():return False
    daypk=max(head,day_peak);buildingpk=max(daypk,building_peak)
    close=daypk>=.5*max(1.,buildingpk) and head<.70*daypk
    open1=daypk<.70*max(1.,buildingpk) or hour<morning+1.5
    return bool(not close and not open1)

def vacancy_streak(P,gg,cc,hp,fp,prior,phase):
    n=len(prior)
    if (phase!='core' or any(np.shape(x)!=(n,)for x in (P,gg,cc,hp)) or np.ndim(fp)!=2 or np.shape(fp)[1]!=n
        or not all(np.isfinite(x).all()for x in (P,gg,cc,hp,fp))):return np.zeros(n,int)
    yes=(cc==0)&(gg>=12.)&(hp<.06)&(P<=.04)&(fp[-1]<=.10)
    return np.where(yes,np.minimum(12,prior+1),0)
