"""Linear heat-service trajectory optimizer. No gateway, evaluator, room IDs,
future readings or simulator imports. Positive q removes thermal kW.
For fixed SAT/pressure/run, exact T(q) is affine; the flow envelope is linear.
A nonlinear physical-cost and quantization check follows the LP ranking.
"""
import numpy as np
from scipy.optimize import linprog

def native_model(x,F,g,m,H,drift=None):
    n=len(x);drift=np.zeros(n) if drift is None else np.asarray(drift,float)
    z=np.empty((H,n));A=np.zeros((H,n,H,n));I=np.diag(g)
    prev=np.asarray(x,float);D=np.zeros((n,H,n))
    for t in range(H):
        z[t]=F+m*(prev-x)+t*drift
        A[t]=m[:,None,None]*D;A[t,:,t,:]-=I
        prev=z[t];D=A[t]
    return z,A.reshape(H*n,H*n)

def rom_model(cur,H0,drift,E,B,slow,alpha,H):
    n=len(cur);K=len(alpha);E=np.array(E,float).copy();alpha=np.array(alpha,float)
    z=np.empty((H,n));A=np.zeros((H,n,H,n));D=np.zeros((K,n,H,n))
    for t in range(H):
        z[t]=H0+t*drift+np.einsum('kij,kj->i',slow,E)
        A[t]=np.einsum('kij,kjwh->iwh',slow,D);A[t,:,t,:]-=B
        E*=1-alpha[:,None];D*=1-alpha[:,None,None,None]
        for k in range(K):D[k,:,t,:]-=alpha[k]*np.eye(n)
    return z,A.reshape(H*n,H*n)

def q_from_flow(F,B,air,S):
    n=len(F);air=np.asarray(air,float)
    T=np.linalg.solve(np.eye(n)+B*air[None,:],F+B@(air*S))
    return air*(T-S),T

def eval_plan(z,A,q,S,R,peak,pat,area,out,cur,we,fan,COP,air_cap,air_min,air_max,upper,lower,term=None):
    H,n=z.shape;T=z+(A@q.ravel()).reshape(H,n);S=np.asarray(S,float);p=np.asarray(peak,float);pat=np.asarray(pat,bool)
    ret=np.r_[float(cur@area),T[:-1]@area];mix=R*ret+(1-R)*out
    sup=np.minimum(S,mix)
    flow=np.divide(q,np.maximum(T-sup[:,None],.1),where=np.ones_like(q,dtype=bool));flow[~pat]=0.
    power=flow.sum(1)*(fan*p*p*(2-R)+np.maximum(0.,mix-S)/COP)
    cost=float(we@power)
    valid=(np.isfinite(T).all() and np.isfinite(flow).all() and np.all(q>=-1e-7) and np.all(flow[pat]>=air_min[pat,None]-3e-6) and np.all(flow<=air_max[:,None]+3e-6) and np.all(flow.sum(1)<=air_cap+1e-6) and np.all(T<=upper+2e-6) and np.all(T>=lower-2e-6))
    if np.any(np.abs(q[~pat])>1e-6):valid=False
    if term is not None:cost+=float(term(T,q))
    return dict(valid=bool(valid),cost=cost,temperature=T,air=flow,q=q,power=power)

def solve(z,A,pat,S,R,peak,area,out,cur,we,fan,COP,air_cap,AIR,dmin,upper,lower,first_q=None,terminal_extra=None,objective='energy',q_anchor=None,capacity_reference=None):
    """For one shared schedule, optimize all room heat service simultaneously.
    Temperature, legal minimum/maximum airflow, total capacity, and optional
    terminal bounds are linear constraints. Fix first q for a matched baseline.
    S is conservative fixed supply for each step; mixed return is checked outside.
    """
    H,n=z.shape;N=H*n;pat=np.asarray(pat,bool);S=np.asarray(S,float);R=np.asarray(R,float);peak=np.asarray(peak,float)
    mflat=pat.repeat(n);Z=z.ravel();I=np.eye(N);L=np.asarray(lower,float).ravel();U=np.asarray(upper,float).ravel();Sx=np.repeat(S,n)
    mn=AIR*peak*dmin;mx=AIR*peak
    loair=np.repeat(mn,n);hiair=np.repeat(mx,n);ix=np.flatnonzero(mflat)
    # q<=amax*(T-S); q>=amin*(T-S). For off, bound q=0.
    mats=[A,-A,(I-hiair[:,None]*A)[ix],(-I+loair[:,None]*A)[ix]]
    vals=[U-Z,Z-L,(hiair*(Z-Sx))[ix],(-loair*(Z-Sx))[ix]]
    capmat=np.zeros((H,N));lowtemp=np.asarray(lower,float) if capacity_reference is None else np.asarray(capacity_reference,float)
    # Conservative airflow capacity, using lowest allowed room temperature.
    for t in range(H):
        if pat[t]:capmat[t,t*n:(t+1)*n]=1/np.maximum(lowtemp[t]-S[t],.2)
    mats.append(capmat[pat]);vals.append(np.full(pat.sum(),air_cap))
    if terminal_extra is not None:
        mat,b=terminal_extra;mats.append(mat);vals.append(b)
    if first_q is not None:
        first_q=np.asarray(first_q,float)
        if np.any(first_q < -1e-7):return None
        fixed=[(max(0.,float(q)),max(0.,float(q))) for q in first_q]
    else:fixed=[]
    bounds=fixed+[(0.,None) if mflat[i] else (0.,0.) for i in range(len(fixed),N)]
    target=np.clip((np.asarray(upper)+np.asarray(lower))/2.,np.asarray(lower),np.asarray(upper))
    # Approximate energy per kW of delivered room cooling. Linearization near
    # the upper comfort boundary, updated on a second LP only if needed.
    target=np.asarray(upper) if q_anchor is None else np.asarray(q_anchor)
    ret=np.r_[float(cur@area),target[:-1]@area]
    mix=R*ret+(1-R)*out
    supply=np.minimum(S,mix)
    per_air=we*(fan*peak*peak*(2-R)+np.maximum(0.,mix-S)/COP)
    cost=(per_air[:,None]/np.maximum(target-supply[:,None],.2)).ravel()
    if objective=='thermal':cost=np.repeat(we,n)
    try:
        res=linprog(cost,A_ub=np.vstack(mats),b_ub=np.concatenate(vals),bounds=bounds,method='highs-ds', options={'maxiter':250})
    except (ValueError,TypeError,ArithmeticError):return None
    if not res.success or not np.isfinite(res.x).all():return None
    q=res.x.reshape(H,n)
    e=eval_plan(z,A,q,S,R,peak,pat,area,out,cur,we,fan,COP,air_cap,mn,mx,upper,lower)
    if not e['valid']:return None
    e.update(pattern=pat.copy(),sat=S.copy(),recirc=R.copy(),pressure=peak.copy(),linear_cost=float(res.fun))
    return e

def post_model(n,H,offsets,*,g=None,m=None,B=None,slow=None,alpha=None):
    """Linear effect of heat services on passive post-horizon temperature.
    Only differences matter; weather and future occupancy cancel by comparing
    identical forecast disturbances. No future measurements needed.
    Offsets start at 1 for the first post-horizon step.
    """
    rows=[]
    for h in offsets:
        t=H+int(h)-1;R=np.zeros((n,H,n))
        for j in range(H):
            lag=t-j
            if B is None:R[:,j,:]=-np.diag(g*m**lag)
            else:R[:,j,:]=-np.einsum('kij,k->ij',slow,alpha*(1-alpha)**(lag-1))
        rows.append(R.reshape(n,H*n))
    return np.vstack(rows)
