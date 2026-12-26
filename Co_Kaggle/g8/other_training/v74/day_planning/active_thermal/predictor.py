"""Public observation + explicit proposed command -> temperature forecast 2 calls later."""
import numpy as np
from numba import njit
AIR=1.2*1.006*2.*np.sqrt(200./2000.)
WATER=1000.*4.18*.108*np.sqrt(20.)/3600.
FEATURES=('constant','Ttrend','native_current_delta','native_idle_delta','slab_gap','slab_flux','outdoor_gap','env_flux','peer_gap','pending_thermal','observed_thermal','pending_heat','pending_cool','proposed_air_service','proposed_reheat_service','proposed_net_heat','proposed_net_cool','room_slab_area_gap','room_env_exposure','room_env_area','room_pending_per_area','room_proposed_air_per_area','room_proposed_coil_per_area','public_head_per_room','schedule','sun_sin','sun_cos','peer_delta')
def design(X,G,a,ahu):
    """Time-major tensor or one tick promoted to time-major. 'a' is candidate AT t."""
    T=X[:,:,0].astype(float);cur=X[:,:,8].astype(float);idle=X[:,:,9].astype(float);dt=X[:,:,1].astype(float);gain=X[:,:,5].astype(float)
    outside=X[:,:,21].astype(float); tank=G[:,6,None];area=np.maximum(1.,X[:,:,22].astype(float));exposure=X[:,:,23];frac=X[:,:,24];n=T.shape[1]
    d,v,r,s,p,rc,wr,wt,wp=[a[:,:,i].astype(float) for i in range(9)]
    Q=AIR*np.maximum(1.,np.sqrt(np.clip(5.*(p+1.),0.,10.)))*np.maximum(.10,.5*(1.+d))*r
    water=.5*(1.+v)*np.sqrt(np.clip(.5*(wp+1.),0,1))*wr
    ret=np.empty_like(T)
    for k in np.unique(ahu):
        group=ahu==k;w=frac[:,group];w=np.where(np.isfinite(w).all(axis=1,keepdims=True)&(w.sum(axis=1,keepdims=True)>0),w,1);w=w/w.sum(axis=1,keepdims=True)
        ret[:,group]=(cur[:,group]*w).sum(axis=1,keepdims=True)
        Q[:,group]*=np.minimum(1.,(20*1.2*1.006)/np.maximum(Q[:,group].sum(axis=1,keepdims=True),1.e-12))
    rec=np.minimum(.70,.5*(1.+rc))
    mixed=rec*ret+(1.-rec)*outside;supply=np.minimum(295.+10*s,mixed)
    reheat=np.minimum(np.minimum(WATER*water,Q)*np.maximum(0.,tank-supply),Q*np.maximum(0.,308.15-supply))
    air=Q*(supply-idle);net=air+reheat;scale=gain/(1.+gain*Q)
    base=idle+scale*net
    pend=X[:,:,20];obs=X[:,:,17];slab=X[:,:,10]-T;ext=outside-T
    hour=G[:,4,None];bcast=lambda z:np.broadcast_to(z,T.shape)
    peer=np.nanmean(T,axis=1,keepdims=True)-T;peerdt=np.nanmean(dt,axis=1,keepdims=True)-dt
    features=[np.ones_like(T),dt,cur-T,idle-cur,slab,slab*X[:,:,11],ext,ext*X[:,:,12],peer,
        gain*pend,gain*obs,gain*np.maximum(pend,0),gain*np.minimum(pend,0),scale*air,scale*reheat,
        scale*np.maximum(net,0),scale*np.minimum(net,0),slab/np.sqrt(area),ext*exposure,ext/np.sqrt(area),pend/area,air/area,reheat/area,
        bcast(G[:,0,None]/n),bcast(G[:,2,None]),bcast(np.sin(hour*np.pi/12)),bcast(np.cos(hour*np.pi/12)),peerdt]
    mode=np.select([(r>.5)&(water>1e-8),(r>.5)&(supply<mixed-1e-6),r>.5],[2,3,1],default=0).astype(np.int32)
    return np.stack(features,-1),base,mode
@njit(cache=True)
def stream(Z,base,T,w,prec=65.,decay=.9988):
    nt,n,k=Z.shape;W=np.empty((n,k));P=np.zeros((n,k,k))
    for j in range(n):
        W[j]=w
        for f in range(k):P[j,f,f]=1./prec
    out=np.full((nt,n),np.nan)
    for t in range(nt):
        for j in range(n):
            if t>=2 and np.isfinite(Z[t-2,j,0]) and np.isfinite(T[t,j]):
                z=Z[t-2,j];q=P[j]@z
                denom=decay+z@q;err=T[t,j]-base[t-2,j]-z@W[j]
                W[j]+=max(-2.,min(2.,err))*q/denom
                P[j]=(P[j]-np.outer(q,q)/denom)/decay
            if np.isfinite(Z[t,j,0]):out[t,j]=base[t,j]+Z[t,j]@W[j]
    return out
def std(Z,mu,sd):
    valid=np.isfinite(Z).all(axis=-1);X=np.clip((Z-mu)/sd,-20.,20.);X[...,0]=1.;X[~valid]=np.nan
    return X
