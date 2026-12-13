"""Exact marker debits for a mobile near-45 degree chain at W<=14.531."""
import json
import numpy as np
Q=10**12
R=707106781186
U=R+1
W=14531*Q//1000
assert 2*R*R < Q*Q < 2*U*U
# Strictly interior phase choices admit a tiny generic perturbation.
F=[v*Q//1000 for v in range(532,1000,25)]+[999*Q//1000]
F=np.array(sorted(set(F)),dtype=np.int64)
GRID=F[:,None]+Q*np.arange(14,dtype=np.int64)[None,:]
assert np.all((W-14*Q<GRID[:,0])&(GRID[:,0]<Q))
def count(box,m,eps,angle):
    x,X,y,Y=box
    j=np.arange(m,dtype=np.int64)
    def distances(a,b):
        # Actual center ranges by unit and coordinate. Keep 2 closest
        # wall-safe grid marks on each axis (no enumeration beyond these
        # is needed for a lower bound).
        d=np.maximum(abs(GRID[:,None,:]-(a+j*R)[None,:,None]),abs(GRID[:,None,:]-(b+j*U)[None,:,None]))
        return np.sort(d,axis=2)[:,:,:2]
    dx,dy=distances(x,X),distances(y,Y)
    # Rotation by at most angle/Q bounds enlargement of the L1 norm by 1+angle/Q.
    # Subtract both independent center movements. Strict containment gives a generic wiggle.
    room=R*Q//(Q+angle)-2*eps
    marks=((dx[:,None,:,:,None]+dy[None,:,:,None,:])<room).sum((2,3,4))
    return int(marks.max())
def proof(m,eps,angle,target):
    # First/last squares each have axis half-extent >= R*cos(angle/Q) > R-angle.
    # Domain outward-rounded independently; wall value W chosen above requested gate.
    start=R-angle-eps
    stop=W-m*R+angle+eps
    st=[(start,stop,start,stop,0)]
    visited=0;worst=10**9;depth=0
    while st:
        x,X,y,Y,d=st.pop(); visited+=1
        k=count((x,X,y,Y),m,eps,angle)
        if k>=target:
            worst=min(k,worst);depth=max(d,depth)
            continue
        if d==14:
            return dict(target=target,visited=visited,closed=False,uncovered=[x,X,y,Y],guard_epsilon=eps,guard_angle=angle)
        if X-x>=Y-y:
            w=(X+x)//2;st.extend(((w,X,y,Y,d+1),(x,w,y,Y,d+1)))
        else:
            w=(Y+y)//2;st.extend(((x,X,w,Y,d+1),(x,X,y,w,d+1)))
    return dict(target=target,visited=visited,closed=True,depth=depth,min_confirmed_debit=worst,
                guard_epsilon=eps,guard_angle=angle,total_if_others_upright=196-worst+m,
                nonupright_outside_chain_required_for_197=197-(196-worst+m))
def main():
    report={}
    for m,aim,near in zip(range(14,19),(19,21,22,24,25),(17,19,20,22,24)):
        res=[]
        for eps,angle,demand in [(0,0,aim),(Q//50,Q//100,near),(Q//20,Q//100,m+1)]:
            v=proof(m,eps,angle,demand)
            assert v["closed"], (m,eps,angle,demand,v)
            res.append(v)
        report[str(m)]=res
    print(json.dumps(dict(width=W,unit=Q,radius_bounds=[R,U],phase=F.tolist(),domains=report,
        clipped_profiles=[dict(span=k,retained=m,removed=k-m,
            debit_ideal=report[str(k)][0]["min_confirmed_debit"]-2*(k-m),
            debit_near=report[str(k)][1]["min_confirmed_debit"]-2*(k-m),
            ideal_extra_tilts=1+report[str(k)][0]["min_confirmed_debit"]-2*(k-m)-m,
            near_extra_tilts=1+report[str(k)][1]["min_confirmed_debit"]-2*(k-m)-m)
        for k in range(14,19) for m in range(14,k+1)]),indent=2))
if __name__=="__main__":main()
