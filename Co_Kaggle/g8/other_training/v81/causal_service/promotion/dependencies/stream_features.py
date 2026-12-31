"""Incremental exact-order public-feature adapter for the research return head.
Fixed-size ring, never stores true room count or evaluator signals. This is
not integrated into V81. The context clock is the causal request index.
"""
import numpy as np
class OnlineReturnFeatures:
    HISTORY=10*288+1
    def __init__(self,rooms,room_names,global_names,pred_names):
        self.R=rooms;self.rn=list(room_names);self.gn=list(global_names);self.pn=list(pred_names);self.t=-1
        self.daily=np.full((self.HISTORY,rooms,2),np.nan,np.float32)
        self.weekday=np.full(self.HISTORY,np.nan,np.float32)
        self.short=np.full((36,rooms,6),np.nan,np.float64)
        self.names=None
    def step(self,X,G,P):
        X=np.asarray(X,float);G=np.asarray(G,float);P=np.asarray(P,float);R=self.R
        assert X.shape==(R,len(self.rn)) and G.shape==(len(self.gn),) and P.shape==(R,len(self.pn))
        self.t+=1;t=self.t;xx=dict(zip(self.rn,X.T));gg=dict(zip(self.gn,G));pp=dict(zip(self.pn,P.T))
        def b(v):return np.broadcast_to(np.asarray(v),(R,))
        def relative(v):
            m=np.isfinite(v);return v-np.mean(v[m]) if m.any() else np.full(R,np.nan)
        features=[];names=[]
        def add(k,v):features.append(b(v));names.append(k)
        hour=gg['clock_hour'];weekday=gg['weekday'];head=gg['headcount_gateway']
        for k,v in [
          ('hour_sin',np.sin(2*np.pi*hour/24)),('hour_cos',np.cos(2*np.pi*hour/24)),
          ('weekday_sin',np.sin(2*np.pi*weekday/7)),('weekday_cos',np.cos(2*np.pi*weekday/7)),
          ('is_weekend',float(weekday>=5)),('headcount_per_room',head/R),('headcount_delta_per_room',gg['headcount_delta']/R),
          ('schedule_now',gg['schedule_now']),('schedule_soon',gg['schedule_soon']),('days_experience',t/288.),('log_num_rooms',np.log1p(R))]:add(k,v)
        base=pp['base_supported']>.5;scaled=pp['scaled_supported']>.5
        add('v72_base_supported',base);add('v72_scaled_supported',scaled)
        for k in ('room_supported','room_evidence_supported','p_vacant_now','p_vacant_action','p_joint_vacant','expected_now','expected_action','present_p0','present_mean','present_sd','future60_supported','future60_p0','future60_mean','future60_sd','matching_days','complete_weekdays','scaled_p0','scaled_p_action','scaled_p_joint','scaled_mean','scaled_action_mean','profile_urgency','profile_lead_slot','profile_matching_days'):add('v72_'+k,pp[k])
        p0=np.where(base,pp['p_vacant_action'],np.where(scaled,pp['scaled_p_action'],np.nan));mu=np.where(base,pp['expected_action'],np.where(scaled,pp['scaled_action_mean'],np.nan));pn=np.where(base,pp['p_vacant_now'],np.where(scaled,pp['scaled_p0'],np.nan))
        add('effective_p_action',p0);add('effective_p_now',pn);add('effective_expected_count',mu)
        lo=gg['comfort_low_K'];hi=gg['comfort_high_K'];meas=xx['measured_K'];out=xx['outdoor_K']
        for k,v in [
         ('measured_minus_high',meas-hi),('measured_minus_low',meas-lo),('outside_minus_room',out-meas),('outside_minus_high',out-hi),
         ('room_delta',xx['delta_measured_K']),('innovation',xx['innovation_kW']),('innovation_relative',relative(xx['innovation_kW'])),
         ('gain',xx['gain_K_per_kW']),('memory',xx['thermal_memory']),('sigma',xx['prediction_sigma_K']),('idle_minus_current',xx['idle_pred_K']-xx['current_pred_K']),
         ('current_minus_high',xx['current_pred_K']-hi),('slab_gap',xx['slab_gap_K']),('slab_coupling',xx['slab_coupling']),('ua_env',xx['ua_env']),
         ('observed_net',xx['observed_net_kW']),('pending_net',xx['pending_net_kW']),('log_area',np.log1p(np.maximum(0,xx['area_cells']))),
         ('relative_area',relative(np.log1p(np.maximum(0,xx['area_cells'])))),('wall_exposure',xx['wall_exposure']),('ahu_area_fraction',xx['ahu_area_fraction']),
         ('stable',xx['stable']),('previous1_damper',xx['previous1_damper_cmd']),('previous1_valve',xx['previous1_valve_cmd']),('previous1_run',xx['previous1_ahu_run']),
         ('previous1_sat',xx['previous1_ahu_sat_cmd']),('previous1_pressure',xx['previous1_ahu_pressure_cmd']),('damper_change',xx['previous1_damper_cmd']-xx['previous2_damper_cmd']),
         ('temp_relative',relative(meas)),('delta_relative',relative(xx['delta_measured_K'])),('innovation_per_area',xx['innovation_kW']/np.maximum(1.,xx['area_cells']))]:add(k,v)
        slot=t%self.HISTORY;self.daily[slot,:,0]=p0;self.daily[slot,:,1]=mu;self.weekday[slot]=weekday
        sr=t%36;self.short[sr]=np.stack([p0,mu,b(head/R),xx['innovation_kW'],xx['delta_measured_K'],out],-1)
        rolling={}
        for h in (3,12,36):
            z=self.short[(t-np.arange(min(h,t+1)))%36];good=np.isfinite(z);n=good.sum(0)
            rolling[h]=np.divide(np.where(good,z,0).sum(0),n,out=np.full((R,6),np.nan),where=n>0)
        keys=('p_action','expected_count','headcount','innovation','delta','outdoor')
        for j,k in enumerate(keys):
            for h in (3,12,36):add(k+'_rolling'+str(h),rolling[h][:,j])
            for h in (1,6,12):add(k+'_change'+str(h),self.short[sr,:,j]-(self.short[(t-h)%36,:,j] if t>=h else np.nan))
        starts=t-288*np.arange(1,11)
        idx=starts[:,None]+np.arange(36)[None,:]
        prior=self.daily[idx%self.HISTORY].astype(np.float64);prior[starts<0]=np.nan
        same=(starts>=0)&((self.weekday[starts%self.HISTORY]<5)==(weekday<5))
        wt=(1./np.arange(1,11))*same
        def combine(x,days):
            good=np.isfinite(x[:days]);w=wt[:days,None]*good;ws=w.sum(0)
            return np.divide((np.where(good,x[:days],0)*w).sum(0),ws,out=np.full(R,np.nan),where=ws>0),ws
        for h in (3,6,12,24,36):
            z=prior[:,:h,:,0];valid=np.isfinite(z).all(1);m=np.where(valid,np.min(np.where(np.isfinite(z),z,1.),axis=1),np.nan)
            add('prior_day_vacancy_min_'+str(h),m[0])
            for d in (5,10):
                value,w=combine(m,d);add('daily'+str(d)+'_vacancy_min_'+str(h),value)
                if h==12:add('daily'+str(d)+'_history_weight',w)
        for h in (1,12,36):
            z=prior[:,:h,:,1];valid=np.isfinite(z).all(1);m=np.where(valid,np.mean(np.where(np.isfinite(z),z,0.),axis=1),np.nan)
            for d in (5,10):
                value,_=combine(m,d);add('daily'+str(d)+'_count_mean_'+str(h),value)
        for j,k in enumerate(('p_action','expected')):
            for dd,word in ((288,'yesterday'),(576,'two_days_ago')):
                add(k+'_'+word,self.daily[(t-dd)%self.HISTORY,:,j] if t>=dd else np.nan)
        f=np.stack(features,-1).astype(np.float32);f[~np.isfinite(f)]=np.nan
        if self.names is None:self.names=names
        else:assert self.names==names
        return f
