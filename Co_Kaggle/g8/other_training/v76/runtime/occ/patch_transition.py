"""Optional additional V76 stateless transition optimizations.

Apply after patch_occ.patch_source. No cached inference/room/model state.
"""

def patch_source(src):
    if 'def _v76_transition_mass' in src:raise ValueError('transition patch already applied')
    body_start=' d=np.arange(N1+1)[None,:]-np.arange(N0+1)[:,None];neg=d<0;pos=d>0;zero=d==0;K=np.maximum(np.abs(d)-1,0)'
    body_end=' j=q0[...,None]*w;idx=d+N0'
    beg=src.index(body_start);end=src.index(body_end,beg)+len(body_end)
    prior=src[beg:end]
    if src.count(prior)!=2:raise ValueError('unexpected baseline transition blocks')
    # Preserve the original calculator for tiny inputs/nonfinite internals.
    helper='def _v76_transition_mass(q0,N0,N1,old,p,ln,lp):\n R=len(q0)\n'+''' if max(N0,N1) >= 12 and np.isfinite(p).all() and np.isfinite(ln).all() and np.isfinite(lp).all():
  # Every (old,new) pair has exactly one applicable sign. Evaluate only
  # the appropriate Poisson mass. A negative event is already required
  # in the departure normalizer; reuse it rather than exponentiating twice.
  # Keep the R x Qold x Nold shape for the old lexicographic sum order.
  Q0,Q1=N0+1,N1+1
  mx=max(N0,N1)
  lg=_V76_LOG_FACTORIAL if mx<_V76_LOG_FACTORIAL.size else np.array([math.lgamma(i+1) for i in range(mx+1)],float)
  w=np.empty((R,Q0,Q1),float)
  diag=np.arange(min(Q0,Q1))
  w[:,diag,diag]=p[:,diag,1]
  if N0:
   oi,mag=np.tril_indices(Q0,k=-1,m=N0)
   lam=np.maximum(ln,1.e-12)
   dep=np.zeros((R,Q0,N0),float)
   dep[:,oi,mag]=np.exp(np.clip(-lam[:,oi]+mag*np.log(lam)[:,oi]-lg[mag],-700.,0.))
   norm=np.maximum(dep.sum(-1),1.e-300)
   dest=oi-1-mag
   if N1<N0-1:
    ok=dest<=N1
    oi,mag,dest=oi[ok],mag[ok],dest[ok]
   w[:,oi,dest]=p[:,oi,0]*(dep[:,oi,mag]/norm[:,oi])
  if N1:
   oi,dest=np.triu_indices(Q0,k=1,m=Q1)
   mag=dest-oi-1
   lam=np.maximum(lp,1.e-12)
   w[:,oi,dest]=p[:,oi,2]*np.exp(np.clip(-lam[:,oi]+mag*np.log(lam)[:,oi]-lg[mag],-700.,0.))
  idx=(np.arange(Q1)[None,:]-np.arange(Q0)[:,None])+N0
  return q0[...,None]*w,idx
''' + prior+'\n return j,idx\n\n'
    src=src.replace(prior,' j,idx=_v76_transition_mass(q0,N0,N1,old,p,ln,lp)')
    src=src.replace('def transition_joint(prior,',helper+'def transition_joint(prior,',1)
    old=''' if V75_OCC_SPEED_ENABLED:
  ev=_v75_signed_event_sums(j,N0,N1)
 else:
  ev=np.zeros((R,N0+N1+1))
  for k in range(ev.shape[1]):ev[:,k]=j[:,idx==k].sum(1)
 conditioned=fast_condition(ev,N1-N0+R*N0) if N0>0 else None
 if conditioned is not None:
  factor=np.divide(conditioned,ev,out=np.zeros_like(ev),where=ev>0);j=j*factor[:,idx]'''
    new=''' if N0:
  if V75_OCC_SPEED_ENABLED:
   # Directly aggregate each room's nonnegative cells by signed-event
   # index (room-local FP64). Small bands keep the original diagonal sum.
   if N0+N1>=16 and R <= N0+N1:
    bins=idx.ravel()
    ev=np.empty((R,N0+N1+1))
    for room in range(R):
     ev[room]=np.bincount(bins,weights=j[room].ravel(),minlength=ev.shape[1])
   else:
    ev=_v75_signed_event_sums(j,N0,N1)
  else:
   ev=np.zeros((R,N0+N1+1))
   for k in range(ev.shape[1]):ev[:,k]=j[:,idx==k].sum(1)
  conditioned=fast_condition(ev,N1-N0+R*N0)
  if conditioned is not None:
   factor=np.divide(conditioned,ev,out=np.zeros_like(ev),where=ev>0);j=j*factor[:,idx]'''
    if src.count(old)!=2:raise ValueError('unexpected signed-event blocks')
    return src.replace(old,new)
