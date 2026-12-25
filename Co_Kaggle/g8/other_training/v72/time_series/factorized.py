"""Causal vacancy-history × conditional arrival hazard. True room vacancy is
an offline auxiliary label only; inference uses a learned distribution.
The reward-label alignment makes 11-j previously observed vacant intervals
necessary for an event in future action bin j, j=0..11.
"""
from __future__ import annotations
import numpy as np
from temporal_model import HORIZON,sigmoid
H=HORIZON
ELIG=(np.arange(12)[:,None]>=11-np.arange(12)[None,:]).astype(np.float32)

def softmax(x):
    z=np.exp(x-x.max(axis=1,keepdims=True));return z/z.sum(axis=1,keepdims=True)

def vacancy_streak(count_now):
    """Offline auxiliary target; no observed room-level count is used live."""
    a=np.asarray(count_now);streak=np.zeros(a.shape,np.int32);run=np.zeros(a.shape[1],np.int32)
    for t in range(len(a)):
        run=np.where(a[t]==0,np.minimum(run+1,11),0);streak[t]=run
    return streak

def probabilities(y,offset):
    hazard=sigmoid(y[:,:H]+offset);streak=softmax(y[:,H:2*H]);gate=streak@ELIG
    return hazard*gate,streak,gate,hazard

def factor_loss(y,offset,target,risk,streak_truth,aux=.3,penalty=.002):
    unconditional,streak,gate,hazard=probabilities(y,offset);q=np.clip(unconditional,1e-6,1-1e-6);Y=target[:,:H];den=max(float(risk.sum()),1.);N=len(y);li=-(Y*np.log(q)+(1-Y)*np.log1p(-q));aux_loss=-np.log(np.clip(streak[np.arange(N),streak_truth],1e-8,1)).mean();res=y[:,:H];l=float((li*risk).sum()/den+aux*aux_loss+penalty*np.mean(res*res))
    dp=(q-Y)/(q*(1-q))*risk/den;dp*=((unconditional>1e-6)&(unconditional<1-1e-6));dy=np.zeros_like(y);dy[:,:H]=dp*gate*hazard*(1-hazard)+2*penalty*res/res.size
    ds=(dp*hazard)@ELIG.T;ds=streak*(ds-(ds*streak).sum(1,keepdims=True));aux_grad=streak.copy();aux_grad[np.arange(N),streak_truth]-=1.;ds+=aux*aux_grad/N;dy[:,H:2*H]=ds
    return l,dy

def arrival_cdf(y,offset):
    hazard,*_=probabilities(y,offset);return 1-np.cumprod(1-hazard,1)
