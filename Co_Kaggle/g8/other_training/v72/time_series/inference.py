"""Frozen research room-arrival forecasts from public causal input histories.
Not integrated into the HVAC controller; no recovery estimate or action output.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from fit_relative import relative_features
from temporal_model import forward, sigmoid
from factorized import arrival_cdf

W=12
ROOM_CONTEXT=(0,1,2,17,25,26)
# The exact collector's 43 room and 18 global feature columns are defined in
# fresh/spec.py. Room order may be arbitrary but must stay aligned in history.
def causal_features(X,G,raw_schedule):
    X=np.asarray(X,dtype=np.float32);G=np.asarray(G,dtype=np.float32);raw=np.asarray(raw_schedule,dtype=np.float32)
    if X.ndim!=3 or X.shape[-1]!=43 or G.shape!=(X.shape[0],18) or raw.shape!=(X.shape[0],2) or X.shape[1]==0:raise ValueError('input shape violates collector schema')
    n,R,_=X.shape;xvalid=np.isfinite(X);hour=G[:,4];weekday=G[:,5]
    calendar=np.column_stack([np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),np.sin(2*np.pi*weekday/7),np.cos(2*np.pi*weekday/7),raw,G[:,0]/R,G[:,1]/R,np.full(n,R,np.float32)]).astype('float32')
    calendar=np.concatenate([calendar,np.isfinite(calendar).astype('float32')],1)
    idx=list(ROOM_CONTEXT);v=xvalid[:,:,idx];ctx=np.where(v,X[:,:,idx],0.);den=v.sum(1);mu=np.where(den>0,ctx.sum(1)/np.maximum(den,1),np.nan);extra=G[:,[6,14,15,16]]
    glob=np.concatenate([calendar,extra,np.isfinite(extra),mu,np.isfinite(mu)],axis=1).astype('float32');full=np.concatenate([X,xvalid.astype('float32'),np.broadcast_to(glob[:,None,:],(n,R,glob.shape[1]))],axis=2).astype('float32');base=np.broadcast_to(calendar[:,None,:],(n,R,calendar.shape[1])).copy()
    e=relative_features({'base':base,'full':full});return e['base'],e['full'][:,:,:294]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class FrozenArrivalPredictor:
    def __init__(self,model_dir=None):
        d=Path(model_dir or Path(__file__).parent/'models');lock=json.loads((d/'checkpoint_lock.json').read_text());self.models={}
        for k,v in lock['checkpoints'].items():
            path=d/(k+'.npz')
            if sha(path)!=v:raise ValueError('checkpoint integrity mismatch')
            with np.load(path,allow_pickle=False) as z:self.models[k]=({a:z[a] for a in z.files if a not in ('mean','std')},z['mean'],z['std'])
    @staticmethod
    def _matrix(x,m,steps):
        p,mu,std=m;z=np.clip(np.where(np.isfinite(x),(x-mu)/std,0.),-10,10).astype('float32');return p,z[-steps:].transpose(1,0,2)
    def predict_latest(self,X,G,raw_schedule):
        """Returns R×12 CDF (arrival within 5, 10, ..., 60 minutes), or abstains
        before complete recent history. No private occupancy label is accepted.
        Caller must provide aligned contiguous five-minute causal observations.
        This is a research forecast, not an actuator or calibrated safety guard.
        """
        n=len(X)
        if n<W:return {'supported':False,'reason':'insufficient_history'}
        # Missing day lags are represented explicitly by masks, as in training.
        # Keep caller-provided history; no future observations may be passed.
        base,full=causal_features(X,G,raw_schedule);bp,bx=self._matrix(base,self.models['calendar_survival'],1);offset=forward(bp,bx)[0][:,:12];out={'calendar_survival':1-np.cumprod(1-sigmoid(offset),1)}
        for name,steps in [('factor_snapshot',1),('factor_gru',W)]:
            p,x=self._matrix(full,self.models[name],steps);out[name]=arrival_cdf(forward(p,x)[0],offset)
        return {'supported':True,'horizon_minutes':np.arange(5,61,5,dtype=int),'probabilities':out}
