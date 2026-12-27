"""Equivalent FP64 kernels for pinned V75. Switch independently for replay."""
HELPER = '''# V75 exact-algorithm faster FP64 occupancy kernels.
V75_OCC_SPEED_ENABLED = True

def _v75_signed_event_sums(j, N0, N1):
    ev=np.empty((j.shape[0],N0+N1+1),dtype=j.dtype)
    for k in range(ev.shape[1]):
        ev[:,k]=np.diagonal(j,offset=k-N0,axis1=1,axis2=2).sum(axis=1)
    return ev

'''
DOT1 = '''        for j in np.flatnonzero(support[i,:min(K,N)+1]):
            t=N-j;out[i,j]=tilted[i,j]*np.dot(pre[i,:t+1],post[i+1,t::-1])'''
CONV1 = '''        if V75_OCC_SPEED_ENABLED:
            width=min(K,N)+1
            v=np.convolve(pre[i],post[i+1])[:N+1]
            out[i,:width]=tilted[i,:width]*v[N:N-width:-1] if width<=N else tilted[i,:width]*v[::-1]
        else:
            for j in np.flatnonzero(support[i,:min(K,N)+1]):
                t=N-j;out[i,j]=tilted[i,j]*np.dot(pre[i,:t+1],post[i+1,t::-1])'''
DOT2 = '''  for k in np.flatnonzero(p[i,:min(Q-1,N)+1]>0):
   t=N-k;out[i,k]=p[i,k]*np.dot(pre[i,:t+1],post[i+1,t::-1])'''
CONV2 = '''  if V75_OCC_SPEED_ENABLED:
   width=min(Q-1,N)+1
   v=np.convolve(pre[i],post[i+1])[:N+1]
   # Keep support/invalid negative behavior of reference.
   valid=p[i,:width]>0
   out[i,:width]=np.where(valid,p[i,:width]*v[::-1][:width],0.)
  else:
   for k in np.flatnonzero(p[i,:min(Q-1,N)+1]>0):
    t=N-k;out[i,k]=p[i,k]*np.dot(pre[i,:t+1],post[i+1,t::-1])'''
SUM = ''' ev=np.zeros((R,N0+N1+1))
 for k in range(ev.shape[1]):ev[:,k]=j[:,idx==k].sum(1)'''
DIAG = ''' if V75_OCC_SPEED_ENABLED:
  ev=_v75_signed_event_sums(j,N0,N1)
 else:
  ev=np.zeros((R,N0+N1+1))
  for k in range(ev.shape[1]):ev[:,k]=j[:,idx==k].sum(1)'''
MAP = '''    for i in range(R):
        nxt = np.full_like(dp, -np.inf)
        for k in range(C):
            v = dp[:C-k] + l[i, k]
            better = v > nxt[k:]
            nxt[k:] = np.where(better, v, nxt[k:])
            back[i, k:] = np.where(better, k, back[i, k:])
        dp = nxt'''
MAP_FAST = '''    if V75_OCC_SPEED_ENABLED and C <= 256 and np.isfinite(p).all():
        # Candidate axis ascending: argmax selects same first maximum as
        # strict > updates. Impossible totals retain zero backpointer.
        targets=np.arange(C)[:,None]-np.arange(C)[None,:]
        allowed=targets>=0
        source=np.maximum(targets,0)
        rows=np.arange(C)
        for i in range(R):
            candidates=np.where(allowed,dp[source]+l[i,None,:],-np.inf)
            choice=candidates.argmax(axis=1)
            dp=candidates[rows,choice]
            back[i]=np.where(np.isfinite(dp),choice,0)
    else:
        for i in range(R):
            nxt = np.full_like(dp, -np.inf)
            for k in range(C):
                v = dp[:C-k] + l[i, k]
                better = v > nxt[k:]
                nxt[k:] = np.where(better, v, nxt[k:])
                back[i, k:] = np.where(better, k, back[i, k:])
            dp = nxt'''
# The fallback's tilt uses exactly zero mass for impossible columns.
CONV1=CONV1.replace('tilted[i,:width]*v[N:N-width:-1] if width<=N else tilted[i,:width]*v[::-1]','tilted[i,:width]*v[::-1][:width]')
def patch_source(src):
    pairs=((DOT1,CONV1,1),(DOT2,CONV2,1),(SUM,DIAG,2),(MAP,MAP_FAST,1))
    for old,new,count in pairs:
        if src.count(old)!=count:
            raise ValueError('occupancy speed anchor mismatch: '+old.splitlines()[0])
        src=src.replace(old,new)
    anchor='def _condition_nonnegative_columns(p,total):'
    if src.count(anchor)!=1:
        raise ValueError('occupancy speed helper anchor mismatch')
    return src.replace(anchor,HELPER+anchor,1)
