"""V72 temporal alternative: learned shared room-state memory, NumPy deployment.
No fixed departure heat amplitude or hidden true previous occupancy.
"""
import numpy as np
from occupancy_model_v72 import (V72Inference,V72_FORMAT,v72_sigmoid,v72_softplus,v72_dm_current,v72_calibrate,v72_admission)
from spec import ROOM_FEATURES
V72_TEMPORAL_FORMAT='v72-variable-support-temporal-occupancy-v1'
V72_TEMPORAL_DIM=16
V72_TEMPORAL_AUX=7

class V72TemporalAux:
    """Strictly causal pulse/service differences. No predetermined pulse sign/amplitude."""
    def __init__(self):self.i=ROOM_FEATURES.index('innovation_centered_kW');self.p=ROOM_FEATURES.index('observed_net_kW');self.s=ROOM_FEATURES.index('stable');self.reset()
    def reset(self):self.history=[]
    def step(self,raw,normalized,supported=True):
        R=len(raw);out=np.zeros((R,V72_TEMPORAL_AUX),np.float32)
        if not supported:self.reset();return out
        cur=np.asarray(normalized,np.float32);mask=(np.asarray(raw)[:,len(ROOM_FEATURES):2*len(ROOM_FEATURES)]>.5)
        iv=mask[:,self.i];pv=mask[:,self.p];out[:,0]=np.where(iv,cur[:,self.i],0.);out[:,4]=np.where(mask[:,self.s],np.asarray(raw)[:,self.s],0.)
        if self.history:
            last,lmask=self.history[-1];ok=iv&lmask[:,self.i];out[:,1]=np.where(ok,last[:,self.i],0.);out[:,3]=np.where(pv&lmask[:,self.p],cur[:,self.p]-last[:,self.p],0.);out[:,6]=ok
            if len(self.history)>1:
                older,omask=self.history[-2];v=ok&omask[:,self.i];out[:,2]=np.where(v,last[:,self.i]-.5*(older[:,self.i]+cur[:,self.i]),0.);out[:,5]=v
        self.history.append((cur.copy(),mask.copy()));self.history=self.history[-2:];return out

def temporal_step(P,x,aux,previous,supported=True):
    h1=np.maximum(0.,x@P['W1']+P['b1']);h2=np.maximum(0.,h1@P['W2']+P['b2']);inp=np.concatenate((h2,aux),axis=-1)
    u=np.tanh(inp@P['Wt']+P['bt']).astype(np.float32);gate=v72_sigmoid(inp@P['Wgate']+P['bgate']).astype(np.float32);state=gate*previous+(1.-gate)*u
    if not supported:state=np.zeros_like(state)
    h=h2+state@P['Wout'];room=h@P['Wr']+P['br'];group=h.mean(axis=0)@P['Wg']+P['bg'];return room,group,state,(h1,h2,inp,u,gate,h)

class V72TemporalInference(V72Inference):
    def __init__(self,artifact):
        if artifact['format']!=V72_TEMPORAL_FORMAT or artifact['temporal_state_dim']!=V72_TEMPORAL_DIM:raise ValueError('V72 temporal artifact mismatch')
        super().__init__({**artifact,'format':V72_FORMAT});self.art=artifact;self.score_mode=artifact['admission_score_mode'];self.aux=V72TemporalAux();self.state=None
        if self.score_mode not in ('direct_joint','conservative_min'):raise ValueError('unknown frozen decision score')
    def reset(self):super().reset();self.aux.reset();self.state=None
    def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
        if reset:self.reset()
        f,supported,total=self.builder.one(X,G,X_valid,G_valid,raw_schedule,reset=reset);R=len(f);empty=np.zeros(R,float)
        if self.state is None or self.state.shape!=(R,V72_TEMPORAL_DIM):self.state=np.zeros((R,V72_TEMPORAL_DIM),np.float32);self.aux.reset()
        if not supported:
            self.state.fill(0.);self.aux.reset();return {'p_vacant_now':empty.copy(),'p_vacant_now_count_distribution':empty.copy(),'p_vacant_action':empty.copy(),'p_joint_vacant':empty.copy(),'admission_score':empty.copy(),'expected_count_now':empty.copy(),'expected_count_action':empty.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False,'supported':False,'admit_vacant':np.zeros(R,bool)}
        x=np.clip((f-self.mean)/self.std,-8.,8.);aux=self.aux.step(f,x,supported);r,g,self.state,_=temporal_step(self.params,x,aux,self.state,supported)
        pn=v72_calibrate(r[:,0],self.cal['vacant_now']);pa=v72_calibrate(r[:,1],self.cal['vacant_action']);pj=v72_calibrate(r[:,2],self.cal['vacant_joint']);dm,expected,_,tau=v72_dm_current(r[:,3],g[0],total)
        if total==0:pn=np.ones_like(pn)
        score=pj if self.score_mode=='direct_joint' else np.minimum(np.minimum(pn,pa),np.minimum(pj,dm));admit=v72_admission(score,total,self.threshold)
        return {'p_vacant_now':pn,'p_vacant_now_count_distribution':dm,'p_vacant_action':pa,'p_joint_vacant':pj,'admission_score':score,'expected_count_now':expected,'expected_count_action':(1.-pa)*(1.+v72_softplus(r[:,4])),'p_building_occupied_action':float(v72_calibrate(g[1],self.cal['building_occupied_action'])),'p_opening_within_30m':float(v72_calibrate(g[2],self.cal['opening_within_30m'])),'opening_applicable':bool(total==0),'opening_deployment_enabled':bool(self.art.get('opening_deployment_enabled',False)),'supported':True,'admit_vacant':admit,'dm_concentration':tau}
