"""History corrections to frozen original sequential count factors.
Causal daily trajectory matching, posterior-only evidence, no state feedback.
"""
from __future__ import annotations
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
from factor_dp import law,tilted,map_same_total,normalize
OFFSETS=(-12,-6,-3,0,3,6,12)
# Fixed similarity kernels and candidate alignments; FIT learns mixture/strength.
PROFILES=('clock5','clock10','traj5','traj10','traj10_global','traj10_recent')
FEATURES=tuple(f'{n}_{s}' for n in PROFILES for s in ('local','shape'))
MODES=('original','clock5','clock10','trajectory5','trajectory10','learned_trajectory')
ALLOWED={'clock5':[0,1],'clock10':[2,3],'trajectory5':[4,5],'trajectory10':[6,7],
         'learned_trajectory':list(range(len(FEATURES)))}
EPS=1e-7

def clock(e):
    """Map public decision clock to preceding observed five-minute interval."""
    sl=(e['slots']-1)%288
    wd=(e['weekday'].astype(int)-(e['slots']==0))%7
    return sl,wd

def past_mean(x,w):
    """Causal strictly earlier slots. y[t] only uses x[:t]."""
    c=np.concatenate([np.zeros((1,)+x.shape[1:],dtype=float),np.cumsum(x,axis=0,dtype=float)])
    t=np.arange(len(x));return c[t]-c[np.maximum(0,t-w)]
def mean_loss(num,den,w):
    n=past_mean(num,w);d=past_mean(den,w)
    return np.divide(n,d,out=np.zeros_like(n),where=d>1e-10),d
def completed_day(sl,p,h,ok):
    R,C=p.shape[1:];a=np.zeros((288,R,C),dtype='f');n=np.zeros(288,int);v=np.zeros(288,bool)
    a[sl[ok]]=p[ok];n[sl[ok]]=h[ok].astype(int);v[sl[ok]]=True
    return (a,n,v)
def shift_day(day,off):
    a,n,v=day;ix=np.arange(288)+off;good=(ix>=0)&(ix<288);i=np.clip(ix,0,287)
    return a[i],n[i],v[i]&good
def candidate(today,hist,off):
    """Each candidate target is a historical (completed-day) slot. Comparison
    uses strictly earlier observed slots today; observed current aggregate may
    compare to historical target aggregate, but current room target posterior
    is not consulted by similarity. Positive offsets allowed for completed day.
    """
    p,H,v=today;q,J,w=shift_day(hist,off);ok=v&w
    # Distance between full categorical count distributions, weighted toward
    # informative occupied patterns; night zeros don't drown out arrival shifts.
    d=.5*((np.sqrt(np.maximum(p,0))-np.sqrt(np.maximum(q,0)))**2).sum(-1)
    conf=(.1+.9*np.maximum(1-p[...,0],1-q[...,0]))*ok[:,None]
    n=d*conf
    a,aa=mean_loss(n,conf,72);b,bb=mean_loss(n,conf,24);c,cc=mean_loss(n,conf,288)
    g=((H-J)/(1+.5*(H+J)))**2;gw=(.1+.9*((H>0)|(J>0)))*ok
    ga,gc=mean_loss((g*gw)[:,None],gw[:,None],72);gb,_=mean_loss((g*gw)[:,None],gw[:,None],24);gg,_=mean_loss((g*gw)[:,None],gw[:,None],288)
    # Similarity weight smoothly increases as informative prefix matches accrue.
    rel=aa/(aa+3.);building=gc/(gc+3.)
    room=.5*a+.2*b+.3*c;recent=.8*b+.2*a
    agg=.5*ga+.2*gb+.3*gg
    now=((H-J)/(1+.5*(H+J)))**2
    agg=(agg*building+.35*now[:,None]*ok[:,None])
    return q,w,rel*room,rel*recent,agg
def weighted_profile(today,history,n,mode,ahead=0):
    """Matching per-room posterior trajectory (or frozen clock-only profile).
    Returns categorical profile and distinct previous observed-day support.
    """
    p,H,v=today;R,C=p.shape[1:]
    if not history:return np.zeros_like(p),np.zeros(288)
    hist=history[-n:]
    targets=[];scores=[];valid=[];support=np.zeros(288)
    offsets=(0,) if mode.startswith('clock') else OFFSETS
    for j,d in enumerate(hist):
        days_ago=len(hist)-j;avail=np.zeros(288,bool)
        for off in offsets:
            if mode.startswith('clock'):
                q,J,ok=shift_day(d,0);score=np.zeros((288,R))
            else:
                q,ok,room,recent,agg=candidate(today,d,off)
                if mode=='traj10_global':dist=agg
                elif mode=='traj10_recent':dist=.65*recent+.35*agg
                else:dist=.65*room+.35*agg
                # Predeclared small shift and age penalties. Relative weight
                # adapts to today's measured past, not current-day future truth.
                temp=10. if mode=='traj10_recent' else 6.
                score=-temp*dist-.025*abs(off)-.045*(days_ago-1)
                score=np.broadcast_to(score,(288,R))
            if ahead:
                q,_,future_ok=shift_day(d,off+ahead);ok=ok&future_ok
            targets.append(q);scores.append(score);valid.append(ok[:,None]);avail|=ok
        support+=avail
    z=np.stack(scores);mask=np.stack(valid);z=np.where(mask,z,-1e8)
    q=np.stack(targets);w=softmax(z,axis=0)*mask;den=w.sum(0,keepdims=True)
    w=np.divide(w,den,out=np.zeros_like(w),where=den>0)
    prof=np.einsum('dtr,dtrc->trc',w,q,optimize=True)
    return prof,support
def make_delta(prof,support,p):
    """One bounded local room preference term and one pooled count-shape term.
    Preserve weak/uncertain evidence; common aggregate factors are removed from
    local correction. Current baseline posterior uncertainty gates any shift.
    """
    R,C=p.shape[1:];pool=prof.mean(1,keepdims=True);current=p.mean(1,keepdims=True)
    n=support[:,None,None]
    # Fixed pseudocount per category: never use the serialized padded support
    # size (which can reflect an aggregate peak occurring later in the episode).
    # Past and current categorical masses alone determine active-support tilts.
    a=prof*n+pool+.005;b=pool*n+pool+.005
    local=np.log(np.maximum(EPS,a))-np.log(np.maximum(EPS,b));local-=local.mean(1,keepdims=True)
    shape=np.log(pool*n+current+.005)-np.log(current*(n+1)+.005)
    uncertainty=np.sqrt(np.clip(1-p.max(-1),0,1))[...,None];confidence=n/(n+1)
    return np.clip(local,-1,1)*uncertainty*confidence,np.clip(shape,-1,1)*uncertainty*confidence
def traces(e,cache):
    """Label-free feature stage; entire current-day array is handled only with
    explicit exclusive-prefix operations. No actual room labels or future total.
    Cache is from original frozen independent filter, never corrected output.
    """
    q=cache['p'];head=cache['head'];good=cache['supported'].all(1)&np.isfinite(head)&(head>=0)
    s,wd=clock(e);day=np.cumsum(np.r_[False,s[1:]<s[:-1]]);T,R,C=q.shape
    out=np.zeros((T,R,C,len(FEATURES)),dtype='f');future={n:np.zeros_like(q,dtype='f') for n in ('clock5','clock10','traj5','traj10')};hist=[[],[]];seen=np.zeros(T,int);day_seen=[0,0]
    for d in np.unique(day):
        ii=np.flatnonzero(day==d);g=int(wd[ii[0]]>=5);sl=s[ii];seen[ii]=day_seen[0];today=completed_day(sl,q[ii],head[ii],good[ii])
        for j,n in enumerate(PROFILES):
            prof,sup=weighted_profile(today,hist[g],5 if n in ('clock5','traj5') else 10,n)
            loc,sh=make_delta(prof,sup,today[0]);out[ii,:,:,2*j]=loc[sl];out[ii,:,:,2*j+1]=sh[sl]
            if n in future:
                ff,fs=weighted_profile(today,hist[g],5 if n in ('clock5','traj5') else 10,n,ahead=12)
                eligible=good[ii]&(sl+12<288)
                future[n][ii[eligible]]=ff[sl[eligible]]
        # Today's prefix can be matched against other complete days, but today
        # can enter memory only after all its observed slots are in the past.
        hist[g].append(today);hist[g]=hist[g][-10:];day_seen[g]+=1
    valid=cache['factor_valid']&good
    out[~valid]=0
    return dict(delta=out,seen=seen,valid=valid,future60=future)
def verify_capture(cache):
    """Read-only check exact original-factor conditioning on observed totals."""
    p=cache['p'];a=cache['raw_factor'];valid=cache['factor_valid']&cache['supported'].all(1);H=cache['head'].astype(int)
    maxerr=0.
    for n in np.unique(H[valid]):
        ii=np.flatnonzero(valid&(H==n));q,_=law(a[ii,:,:n+1],int(n));maxerr=max(maxerr,float(np.abs(q-p[ii,:,:n+1]).max()))
    return maxerr,int(valid.sum())
def training_rows(e,cache,trace,ix):
    H=cache['head'].astype(int);selected=ix[(H[ix]>0)&trace['valid'][ix]&np.any(np.abs(trace['delta'][ix])>1e-10,axis=(1,2,3))]
    y=e['now'].astype(int);a=cache['raw_factor']
    out=[];skipped=0
    for n in np.unique(H[selected]):
        ids=selected[H[selected]==n];lab=y[ids];fact=a[ids,:,:n+1];idx=lab[...,None]
        feasible=np.take_along_axis(fact,idx,axis=-1).squeeze(-1).min(1)>0
        skipped+=int((~feasible).sum());ids=ids[feasible];lab=lab[feasible];fact=fact[feasible];delta=trace['delta'][ids,:,:n+1]
        if len(ids):out.append((int(n),normalize(fact),delta.astype(float),lab))
    return out,skipped
def fit_mode(rows,mode):
    idx=ALLOWED[mode];L=len(idx);data=[];den=0
    for n,a,delta,y in rows:
        f=delta[...,idx];true=np.take_along_axis(f,y[...,None,None],axis=2).squeeze(2)
        data.append((n,a,f,y,true));den+=y.size
    if den==0:return np.zeros(len(FEATURES)),dict(converged=True,objective=0,n=0)
    reg=.01
    def objective(w):
        loss=0.;grad=np.zeros(L)
        for n,a,f,y,true in data:
            u=tilted(a,f@w);q,lz=law(u,n)
            atrue=np.take_along_axis(u,y[...,None],axis=-1).squeeze(-1)
            loss+=lz.sum()-np.log(np.maximum(atrue,1e-300)).sum()
            grad+=np.einsum('trc,trck->k',q,f,optimize=True)-true.sum((0,1))
        return loss/den+reg*np.dot(w,w)/2,grad/den+reg*w
    fit=minimize(objective,np.zeros(L),jac=True,method='SLSQP',bounds=[(0,1)]*L,constraints=[dict(type='ineq',fun=lambda w:1.5-w.sum(),jac=lambda w:-np.ones_like(w))],options={'maxiter':45,'ftol':1e-9})
    w=np.zeros(len(FEATURES));w[idx]=fit.x
    return w,dict(converged=bool(fit.success),objective=float(fit.fun),baseline=float(objective(np.zeros(L))[0]),n=int(den),message=str(fit.message))
def fit_weights(es,caches,traces0):
    rows=[];skipped=0
    for e,c,t in zip(es,caches,traces0):
        v,n=training_rows(e,c,t,np.arange(0,len(e['now']),3));rows+=v;skipped+=n
    ww={};info={'skipped_impossible_true_factor_rows':skipped}
    for n in MODES[1:]:ww[n],info[n]=fit_mode(rows,n)
    return ww,info
def prediction(cache,trace,w=None):
    old=cache['p'];H=cache['head'].astype(int);valid=cache['supported'].all(1);T,R,C=old.shape
    out=old.copy();mp=np.zeros((T,R),int);mf=np.zeros_like(mp)
    changed=np.zeros(T,bool)
    if w is not None and np.any(w>0):
        delta=trace['delta']@w;changed=trace['valid']&valid&(H>0)&(np.max(np.abs(delta),axis=(1,2))>0)
    for n in np.unique(H[valid]):
        ids=np.flatnonzero(valid&(H==n));active=ids[changed[ids]];base=ids[~changed[ids]]
        if len(active):
            p=tilted(cache['raw_factor'][active,:,:n+1],delta[active,:,:n+1]);v,_=law(p,int(n));out[active,:,:n+1]=v;mf[active]=map_same_total(p,int(n))
        if len(base):
            cap=base[cache['factor_valid'][base]];no=base[~cache['factor_valid'][base]]
            if len(cap):mf[cap]=map_same_total(normalize(cache['raw_factor'][cap,:,:n+1]),int(n))
            if len(no):mf[no]=map_same_total(old[no,:,:n+1],int(n))
        mp[ids]=map_same_total(out[ids,:,:n+1],int(n))
    if not np.array_equal(mp[valid].sum(1),H[valid]) or not np.array_equal(mf[valid].sum(1),H[valid]):raise RuntimeError('sum constraint')
    if not np.allclose((out[valid]@np.arange(C)).sum(1),H[valid],atol=2e-7,rtol=0):raise RuntimeError('posterior mean constraint')
    return dict(p=out,map=mp,factor_map=mf,known=valid,overflow=np.zeros(T,bool),bad_prior=~valid,corrected=changed)
